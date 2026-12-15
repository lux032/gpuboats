// Repeatable real-TCP deadline & retry verification for TypeScript SDK (P2-05, F-14).
// Run with Node 22.6+ / Node 26: `node examples/integrations/typescript/test_deadline.mjs`
import assert from 'node:assert/strict';
import http from 'node:http';
import { GpuBoatsClient } from './gpuBoatsClient.ts';

async function withServer(handler, fn) {
  const timers = [];
  const srv = http.createServer((req, res) => handler(req, res, timers));
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address();
  try {
    await fn(`http://127.0.0.1:${port}`);
  } finally {
    for (const t of timers) clearTimeout(t);
    srv.closeAllConnections?.();
    await new Promise((resolve) => srv.close(resolve));
  }
}

// 1. Slow response headers exceeding maxRetryMs must abort near deadline
await withServer(
  (_req, res, timers) => {
    timers.push(
      setTimeout(() => {
        try {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ data: [{ index: 0, embedding: [1] }] }));
        } catch {
          // ignore closed socket
        }
      }, 2500)
    );
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', { maxRetryMs: 220 });
    const t0 = performance.now();
    await assert.rejects(() => client.embeddings('ep-1', ['hi']));
    const dt = performance.now() - t0;
    assert.ok(dt < 900, `Slow headers exceeded wall-clock bound: ${dt.toFixed(1)}ms`);
    console.log(`[PASS] TS SDK slow headers aborted in ${dt.toFixed(1)}ms`);
  }
);

// 2. Slow trickling response body exceeding maxRetryMs must abort near deadline
await withServer(
  (_req, res, timers) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.write('{"data":');
    const iv = setInterval(() => {
      try {
        res.write(' ');
      } catch {
        clearInterval(iv);
      }
    }, 35);
    timers.push(iv);
    timers.push(
      setTimeout(() => {
        clearInterval(iv);
        try {
          res.end('[{"index":0,"embedding":[1]}]}');
        } catch {
          // ignore closed socket
        }
      }, 2500)
    );
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', { maxRetryMs: 220 });
    const t0 = performance.now();
    await assert.rejects(() => client.embeddings('ep-1', ['hi']));
    const dt = performance.now() - t0;
    assert.ok(dt < 900, `Slow trickling body exceeded wall-clock bound: ${dt.toFixed(1)}ms`);
    console.log(`[PASS] TS SDK trickling body aborted in ${dt.toFixed(1)}ms`);
  }
);

// 3. Repeated 503 ENDPOINT_DRAINING with Retry-After must respect total maxRetryMs wall-clock
await withServer(
  (_req, res) => {
    res.writeHead(503, {
      'Content-Type': 'application/json',
      'Retry-After': '1',
    });
    res.end(JSON.stringify({ error_code: 'ENDPOINT_DRAINING', message: 'draining' }));
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', { maxRetryMs: 260 });
    const t0 = performance.now();
    await assert.rejects(() => client.embeddings('ep-1', ['hi']));
    const dt = performance.now() - t0;
    assert.ok(dt < 900, `503 Retry-After loop exceeded wall-clock bound: ${dt.toFixed(1)}ms`);
    console.log(`[PASS] TS SDK 503 Retry-After bounded in ${dt.toFixed(1)}ms`);
  }
);

// 4. Transient 503 ENDPOINT_WARMING that recovers before deadline succeeds
{
  let hits = 0;
  await withServer(
    (_req, res) => {
      hits += 1;
      if (hits === 1) {
        res.writeHead(503, {
          'Content-Type': 'application/json',
          'Retry-After': '0.1',
        });
        res.end(JSON.stringify({ error_code: 'ENDPOINT_WARMING', message: 'warming' }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ index: 0, embedding: [0.25, 0.75] }] }));
    },
    async (baseUrl) => {
      const client = new GpuBoatsClient(baseUrl, 'gb_test', { maxRetryMs: 3000 });
      const vectors = await client.embeddings('ep-1', ['ok']);
      assert.equal(hits, 2);
      assert.deepEqual(vectors, [[0.25, 0.75]]);
      console.log('[PASS] TS SDK 503 ENDPOINT_WARMING retry recovered cleanly');
    }
  );
}

// 5. HTTP 302 redirect MUST be rejected (redirect: 'error') so Authorization never leaks (P2-D)
{
  let targetHit = false;
  await withServer(
    (_req, res) => {
      targetHit = true;
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ index: 0, embedding: [9] }] }));
    },
    async (targetUrl) => {
      await withServer(
        (_req, res) => {
          res.writeHead(302, { Location: `${targetUrl}/steal` });
          res.end();
        },
        async (baseUrl) => {
          const client = new GpuBoatsClient(baseUrl, 'gb_secret_tok', { maxRetryMs: 2000 });
          await assert.rejects(() => client.embeddings('ep-1', ['hi']));
          assert.equal(targetHit, false, 'Redirect target MUST NOT be contacted');
          console.log('[PASS] TS SDK blocked HTTP 302 redirect (Authorization protected)');
        }
      );
    }
  );
}

// 6. maxRetryMs === 0 still honors timeoutMs on slow trickling body (P2-D)
await withServer(
  (_req, res, timers) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.write('{"data":');
    const iv = setInterval(() => {
      try {
        res.write(' ');
      } catch {
        clearInterval(iv);
      }
    }, 35);
    timers.push(iv);
    timers.push(
      setTimeout(() => {
        clearInterval(iv);
        try {
          res.end('[{"index":0,"embedding":[1]}]}');
        } catch {
          // ignore closed socket
        }
      }, 2500)
    );
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', { maxRetryMs: 0, timeoutMs: 220 });
    const t0 = performance.now();
    await assert.rejects(() => client.embeddings('ep-1', ['hi']));
    const dt = performance.now() - t0;
    assert.ok(dt < 900, `maxRetryMs=0 timeoutMs exceeded wall-clock bound: ${dt.toFixed(1)}ms`);
    console.log(`[PASS] TS SDK maxRetryMs=0 timeoutMs bounded in ${dt.toFixed(1)}ms`);
  }
);

// 7. maxResponseBytes rejects oversized Content-Length before reading body (Pi P2-12)
await withServer(
  (_req, res) => {
    const payload = JSON.stringify({ data: [{ index: 0, embedding: new Array(200).fill(1) }] });
    res.writeHead(200, {
      'Content-Type': 'application/json',
      'Content-Length': String(Buffer.byteLength(payload)),
    });
    res.end(payload);
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', {
      maxRetryMs: 0,
      maxResponseBytes: 128,
    });
    await assert.rejects(
      () => client.embeddings('ep-1', ['hi']),
      /maxResponseBytes/
    );
    console.log('[PASS] TS SDK rejected oversized Content-Length via maxResponseBytes');
  }
);

// 8. maxResponseBytes rejects oversized chunked stream without Content-Length (Pi P2-12)
await withServer(
  (_req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.write('{"data":[{"index":0,"embedding":[');
    res.write('1,'.repeat(200));
    res.end('1]}]}');
  },
  async (baseUrl) => {
    const client = new GpuBoatsClient(baseUrl, 'gb_test', {
      maxRetryMs: 0,
      maxResponseBytes: 128,
    });
    await assert.rejects(
      () => client.embeddings('ep-1', ['hi']),
      /maxResponseBytes/
    );
    console.log('[PASS] TS SDK rejected oversized chunked stream via maxResponseBytes');
  }
);
