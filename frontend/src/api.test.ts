import { describe, expect, it, vi } from 'vitest';
import { api, safeUrl, TOKEN_KEY } from './api';

describe('API connection and safe source links', () => {
  it('attaches the session token and JSON body without exposing the token in errors', async () => {
    sessionStorage.setItem(TOKEN_KEY, 'test-token');
    const fetcher = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ detail: 'Unauthorized' }), { status: 401 }));
    vi.stubGlobal('fetch', fetcher);
    await expect(api('/projects', { method: 'POST', body: { title: '研究' } })).rejects.toThrow(
      '本地服务的访问令牌',
    );
    expect(fetcher).toHaveBeenCalledWith(
      '/api/projects',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ Authorization: 'Bearer test-token' }),
        body: JSON.stringify({ title: '研究' }),
      }),
    );
  });
  it('turns a service validation error into an actionable readable message', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify({ detail: [{ msg: '研究问题不能为空' }] }), { status: 422 }),
        ),
    );
    await expect(api('/projects')).rejects.toThrow('研究问题不能为空');
  });
  it('reports a disconnected service instead of returning placeholder data', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(api('/projects')).rejects.toThrow('无法连接本地服务');
  });
  it('rejects executable, file, and malformed source URLs', () => {
    expect(safeUrl('javascript:alert(1)')).toBeUndefined();
    expect(safeUrl('file:///secret')).toBeUndefined();
    expect(safeUrl('data:text/html,unsafe')).toBeUndefined();
    expect(safeUrl('not-a-url')).toBeUndefined();
    expect(safeUrl('https://example.org/paper')).toBe('https://example.org/paper');
  });
});
