import type { PresetsResponse, RenderParams, SessionInfo } from './types'

const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL?.trim() ?? ''
const API_BASE = RAW_API_BASE.replace(/\/+$/, '')

/** 拼接后端接口地址；本地开发留空走 Vite 代理，线上部署指向 HF Spaces 域名。 */
export function apiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`
  return API_BASE ? `${API_BASE}${normalized}` : normalized
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data: unknown = await res.json()
    if (data && typeof data === 'object' && 'detail' in data) {
      if (typeof data.detail === 'string') return data.detail
      if (Array.isArray(data.detail)) {
        const msgs = data.detail
          .map((item: unknown) => {
            if (item && typeof item === 'object' && 'msg' in item && typeof item.msg === 'string') {
              return item.msg
            }
            return null
          })
          .filter((m): m is string => Boolean(m))
        if (msgs.length > 0) return msgs.join('; ')
      }
    }
  } catch {
    // 非 JSON 响应体回退状态码文案
  }
  return `Request failed (${res.status})`
}

export async function fetchPresets(): Promise<PresetsResponse> {
  const res = await fetch(apiUrl('/api/presets'))
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return (await res.json()) as PresetsResponse
}

export async function uploadPortrait(file: File, signal?: AbortSignal): Promise<SessionInfo> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(apiUrl('/api/sessions'), { method: 'POST', body: form, signal })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return (await res.json()) as SessionInfo
}

export async function loadSamplePortrait(sampleId: string, signal?: AbortSignal): Promise<SessionInfo> {
  const url = apiUrl(`/api/sessions/sample?name=${encodeURIComponent(sampleId)}`)
  const res = await fetch(url, { method: 'POST', signal })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return (await res.json()) as SessionInfo
}

export async function uploadReferencePhoto(
  sessionId: string,
  file: File,
  signal?: AbortSignal,
): Promise<{ detected_parts: string[]; analyze_ms: number }> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/reference`), {
    method: 'POST',
    body: form,
    signal,
  })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return (await res.json()) as { detected_parts: string[]; analyze_ms: number }
}

export async function loadSampleReference(
  sessionId: string,
  sampleId: string,
  signal?: AbortSignal,
): Promise<{ detected_parts: string[]; analyze_ms: number }> {
  const url = apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/reference/sample?name=${encodeURIComponent(sampleId)}`)
  const res = await fetch(url, { method: 'POST', signal })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return (await res.json()) as { detected_parts: string[]; analyze_ms: number }
}

export async function clearReferencePhoto(sessionId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/reference`), { method: 'DELETE' })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
}

export async function renderPreviewImage(
  sessionId: string,
  params: RenderParams,
  signal?: AbortSignal,
): Promise<{ blob: Blob; renderMs: number | null }> {
  const res = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/render`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  const msHeader = res.headers.get('X-Render-Time-Ms')
  const renderMs = msHeader ? Number.parseFloat(msHeader) : null
  const blob = await res.blob()
  return { blob, renderMs: Number.isFinite(renderMs) ? renderMs : null }
}

export async function exportFullResImage(
  sessionId: string,
  params: RenderParams,
  exportFormat: 'png' | 'jpeg',
): Promise<Blob> {
  const res = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/export`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...params, export_format: exportFormat }),
  })
  if (!res.ok) throw new Error(await parseErrorMessage(res))
  return await res.blob()
}
