/**
 * A2UI v1.0 Declarative Protocol Processor & Trusted Catalog Schema
 * Strictly enforces SECURITY.md boundaries:
 * - Zero raw HTML/JS execution
 * - Component & attribute allowlist (Trusted Catalog)
 * - URL protocol allowlist (https: or relative / only)
 * - Depth & component count limits
 * - Explicit human confirmation required for resource-consuming actions
 */

export type A2UIComponentType =
  | 'Column'
  | 'Row'
  | 'Heading'
  | 'Text'
  | 'MetricStrip'
  | 'Badge'
  | 'Divider'
  | 'KeyValueTable'
  | 'FormField'
  | 'ActionButton'
  | 'Banner';

export interface A2UIComponentNode {
  id: string;
  type: A2UIComponentType;
  props?: Record<string, unknown>;
  children?: string[];
}

export interface A2UISurfaceState {
  surfaceId: string;
  rootId: string;
  catalogVersion: 'colab-casa/v1';
  components: Record<string, A2UIComponentNode>;
  dataModel: Record<string, unknown>;
}

export type A2UIMessage =
  | {
      type: 'createSurface';
      surfaceId: string;
      rootId: string;
      catalogVersion: 'colab-casa/v1';
      components: A2UIComponentNode[];
      dataModel?: Record<string, unknown>;
    }
  | {
      type: 'updateComponents';
      surfaceId: string;
      components: A2UIComponentNode[];
    }
  | {
      type: 'updateDataModel';
      surfaceId: string;
      patch: Record<string, unknown>;
    }
  | {
      type: 'deleteSurface';
      surfaceId: string;
    };

export interface A2UIActionEvent {
  surfaceId: string;
  actionId: string;
  requiresConfirmation: boolean;
  payload: Record<string, unknown>;
  dataModel: Record<string, unknown>;
}

const ALLOWED_TYPES: ReadonlySet<string> = new Set<A2UIComponentType>([
  'Column',
  'Row',
  'Heading',
  'Text',
  'MetricStrip',
  'Badge',
  'Divider',
  'KeyValueTable',
  'FormField',
  'ActionButton',
  'Banner',
]);

export const MAX_COMPONENTS_PER_SURFACE = 64;
export const MAX_TREE_DEPTH = 8;
export const MAX_RENDERED_NODES = 128;

export const COST_BEARING_ACTIONS: ReadonlySet<string> = new Set([
  'quick_dispatch',
  'run_selected_template',
  'retry_job',
  'unfreeze_account',
]);

const FORBIDDEN_KEYS: ReadonlySet<string> = new Set([
  '__proto__',
  'constructor',
  'prototype',
]);

function isSafeKey(key: string): boolean {
  return Boolean(key) && !FORBIDDEN_KEYS.has(key);
}

export function isSafeUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed || trimmed.includes('\\')) return false;
  if (trimmed.startsWith('/')) return !trimmed.startsWith('//');
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function resolveBinding(
  value: unknown,
  dataModel: Record<string, unknown>
): unknown {
  if (typeof value === 'string' && value.startsWith('$.')) {
    const key = value.slice(2);
    return isSafeKey(key) && Object.hasOwn(dataModel, key) ? dataModel[key] : '';
  }
  return value;
}

export class A2UIMessageProcessor {
  private surfaces = new Map<string, A2UISurfaceState>();

  processMessage(msg: A2UIMessage): void {
    switch (msg.type) {
      case 'createSurface': {
        if (msg.catalogVersion !== 'colab-casa/v1') return;
        const map: Record<string, A2UIComponentNode> = Object.create(null);
        for (const node of msg.components.slice(0, MAX_COMPONENTS_PER_SURFACE)) {
          if (ALLOWED_TYPES.has(node.type) && isSafeKey(node.id)) {
            map[node.id] = node;
          }
        }
        const model: Record<string, unknown> = Object.create(null);
        for (const [k, v] of Object.entries(msg.dataModel ?? {})) {
          if (isSafeKey(k)) model[k] = v;
        }
        this.surfaces.set(msg.surfaceId, {
          surfaceId: msg.surfaceId,
          rootId: msg.rootId,
          catalogVersion: msg.catalogVersion,
          components: map,
          dataModel: model,
        });
        break;
      }
      case 'updateComponents': {
        const s = this.surfaces.get(msg.surfaceId);
        if (!s) return;
        for (const node of msg.components) {
          if (
            ALLOWED_TYPES.has(node.type) &&
            isSafeKey(node.id) &&
            (Object.hasOwn(s.components, node.id) ||
              Object.keys(s.components).length < MAX_COMPONENTS_PER_SURFACE)
          ) {
            s.components[node.id] = node;
          }
        }
        break;
      }
      case 'updateDataModel': {
        const s = this.surfaces.get(msg.surfaceId);
        if (!s) return;
        for (const [k, v] of Object.entries(msg.patch)) {
          if (isSafeKey(k)) s.dataModel[k] = v;
        }
        break;
      }
      case 'deleteSurface': {
        this.surfaces.delete(msg.surfaceId);
        break;
      }
    }
  }

  getSurface(surfaceId: string): A2UISurfaceState | undefined {
    return this.surfaces.get(surfaceId);
  }
}
