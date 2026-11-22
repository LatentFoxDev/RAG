import { vi } from 'vitest';
import type { Project, Settings, Workspace } from '../types';

export const project: Project = {
  id: 'p-review',
  title: '检索评测课题',
  question: '怎样比较检索效果？',
  scope: '',
  archived: false,
  created_at: '2026-10-29T00:00:00Z',
  updated_at: '2026-10-29T00:00:00Z',
};
export const settings: Settings = {
  model_configured: true,
  model_name: 'test-model',
  model_base_url: 'https://example.org/v1',
  search_provider: 'arxiv',
  search_configured: true,
  ranker_loaded: false,
  api_token_required: false,
  capabilities: {},
};
export function makeWorkspace(p = project): Workspace {
  return {
    project: p,
    documents: [],
    claims: [],
    memories: [],
    reports: [],
    runs: [],
    experiments: [],
    messages: [],
    comparisons: [],
  };
}
export function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}
export function mockWorkspace(
  workspace: Workspace,
  options: {
    config?: Settings;
    extra?: Workspace[];
    route?: (path: string, init?: RequestInit) => Response | undefined | Promise<Response | undefined>;
  } = {},
) {
  const workspaces = [workspace, ...(options.extra || [])];
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input);
    const override = await options.route?.(path, init);
    if (override) return override;
    if (path === '/api/settings') return response(options.config || settings);
    if (path === '/api/projects') return response(workspaces.map((item) => item.project));
    const found = workspaces.find((item) => path === `/api/projects/${item.project.id}/workspace`);
    if (found) return response(found);
    return response({ detail: 'Unexpected test route' }, 404);
  });
  vi.stubGlobal('fetch', fetcher);
  return fetcher;
}
