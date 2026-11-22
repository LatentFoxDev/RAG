const BASE = import.meta.env.VITE_API_BASE || '/api';
export const TOKEN_KEY = 'research-agent-access-token';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function headers(): Record<string, string> {
  const token = sessionStorage.getItem(TOKEN_KEY);
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function check(response: Response) {
  if (response.ok) return response;
  let detail = '';
  try {
    const body = await response.json();
    detail =
      typeof body.detail === 'string'
        ? body.detail
        : Array.isArray(body.detail)
          ? body.detail.map((e: { msg?: string }) => e.msg || '输入不符合要求').join('；')
          : '';
  } catch {
    /* HTTP error without a JSON body */
  }
  if (response.status === 401) detail = '连接需要访问令牌，请在设置中填写本地服务的访问令牌。';
  throw new ApiError(detail || `请求未完成（HTTP ${response.status}），请稍后重试。`, response.status);
}

export async function api<T>(
  path: string,
  options: { method?: string; body?: unknown; signal?: AbortSignal } = {},
): Promise<T> {
  try {
    const response = await fetch(BASE + path, {
      method: options.method || 'GET',
      signal: options.signal,
      headers: {
        ...headers(),
        ...(options.body === undefined ? {} : { 'Content-Type': 'application/json' }),
      },
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
    });
    await check(response);
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof TypeError)
      throw new ApiError('无法连接本地服务。请确认 ResearchAgent 后端已启动，然后重试。', 0);
    throw error;
  }
}

export async function upload<T>(path: string, file: File): Promise<T> {
  const data = new FormData();
  data.append('file', file);
  const response = await check(await fetch(BASE + path, { method: 'POST', headers: headers(), body: data }));
  return (await response.json()) as T;
}

export async function imageObjectUrl(path: string, signal?: AbortSignal): Promise<string> {
  const response = await check(await fetch(BASE + path, { headers: headers(), signal }));
  return URL.createObjectURL(await response.blob());
}

export async function download(path: string, filename: string) {
  const response = await check(await fetch(BASE + path, { headers: headers() }));
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function safeUrl(url?: string): string | undefined {
  if (!url) return undefined;
  try {
    const parsed = new URL(url);
    return ['https:', 'http:'].includes(parsed.protocol) ? parsed.href : undefined;
  } catch {
    return undefined;
  }
}

export function formatDate(value?: string, time = false) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString('zh-CN', {
    timeZone: 'Asia/Shanghai',
    month: '2-digit',
    day: '2-digit',
    ...(time ? { hour: '2-digit', minute: '2-digit' } : {}),
  });
}
