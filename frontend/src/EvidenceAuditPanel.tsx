import { useRef, useState } from 'react';
import { FileCheck2, RefreshCw } from 'lucide-react';
import { api, formatDate } from './api';
import { Badge, Button } from './components';
import type { ViewProps } from './context';
import type { Claim, ClaimEvidenceAudit } from './types';

const assessmentLabels = {
  supported: '支持',
  partial: '部分支持',
  contradicted: '存在冲突',
  insufficient: '证据不足',
};
const assessmentTones = {
  supported: 'green',
  partial: 'amber',
  contradicted: 'red',
  insufficient: 'amber',
};

export function EvidenceAuditPanel({
  claim,
  projectId,
  configured,
  busy,
  perform,
  openDocument,
}: {
  claim: Claim;
  projectId: string;
  configured: boolean;
  busy: string;
  perform: ViewProps['perform'];
  openDocument: ViewProps['openDocument'];
}) {
  const [audits, setAudits] = useState<ClaimEvidenceAudit[] | null>(null);
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const inFlight = useRef(false);
  const endpoint = `/projects/${projectId}/claims/${claim.id}/evidence-audits`;
  const auditKey = `evidence-audit-${claim.id}`;
  async function loadAudits() {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      await perform(`${auditKey}-load`, async () => {
        setAudits(await api<ClaimEvidenceAudit[]>(endpoint));
        setHistoryLoaded(true);
      });
    } finally {
      inFlight.current = false;
    }
  }
  async function runAudit() {
    if (inFlight.current || !claim.evidence.length || claim.evidence.length > 6 || !configured) return;
    inFlight.current = true;
    try {
      await perform(
        auditKey,
        async () => {
          const created = await api<ClaimEvidenceAudit>(endpoint, { method: 'POST' });
          setAudits((previous) => [...(previous || []).filter((item) => item.id !== created.id), created]);
        },
        '逐条证据复核已保存，请结合原文人工判断',
      );
    } finally {
      inFlight.current = false;
    }
  }
  return (
    <details className="evidence-audit-panel">
      <summary>逐条查看模型对证据的复核</summary>
      <p className="small muted">
        复核会将主张、引文和所在完整片段发送给已配置的模型服务，逐条检查其关系。结果仅供参考，不会修改已有人工审阅；
        发起复核可能调用模型最多两次并产生费用；请求中断时请先刷新记录，再决定是否重试。
      </p>
      {!configured && <p className="small muted">主模型未配置；仍可查看之前保存的复核记录。</p>}
      {(!claim.evidence.length || claim.evidence.length > 6) && (
        <p className="small muted">逐条复核需要 1 至 6 条已保存、可定位的引文。</p>
      )}
      <div className="audit-actions">
        <Button variant="secondary" disabled={Boolean(busy)} onClick={() => void loadAudits()}>
          <RefreshCw size={14} />
          {audits === null ? '查看已保存复核' : '刷新复核记录'}
        </Button>
        <Button
          variant="secondary"
          loading={busy === auditKey}
          disabled={Boolean(busy) || !configured || !claim.evidence.length || claim.evidence.length > 6}
          onClick={() => void runAudit()}
        >
          <FileCheck2 size={14} />
          发起模型复核
        </Button>
      </div>
      {audits && !audits.length && <p className="small muted">暂无已保存的逐条复核记录。</p>}
      {audits && !historyLoaded && <p className="small muted">当前显示本次复核；可刷新查看全部历史记录。</p>}
      {audits &&
        [...audits].reverse().map((audit) => (
          <div className="evidence-audit-record" key={audit.id}>
            <div className="claim-header">
              <Badge tone={audit.current ? 'neutral' : 'amber'}>
                {audit.current ? '模型复核' : '历史复核 · 原文或主张已变'}
              </Badge>
              <span className="small muted">{formatDate(audit.created_at, true)}</span>
            </div>
            {!audit.current && (
              <p className="small muted">此记录对应以前的主张或来源，请重新核对后再使用。</p>
            )}
            {audit.assessments.map((assessment) => (
              <div className="evidence-audit-assessment" key={assessment.evidence_index}>
                <Badge tone={assessmentTones[assessment.status]}>{assessmentLabels[assessment.status]}</Badge>
                <span className="small muted">
                  {' '}
                  {assessment.source_title} · {assessment.source_scope}
                </span>
                <p>{assessment.reason}</p>
                {assessment.position_ambiguous && (
                  <p className="small muted">引文在片段中重复，请结合上下文人工核对。</p>
                )}
                <button
                  type="button"
                  className="text-button"
                  onClick={() =>
                    openDocument(
                      assessment.evidence.document_id,
                      assessment.evidence.quote,
                      assessment.evidence.locator,
                      assessment.evidence.chunk_span,
                    )
                  }
                >
                  查看对应原文
                </button>
              </div>
            ))}
          </div>
        ))}
      {audits && <p className="small muted">记录的有效性以最近一次刷新为准；引用定位不代表结论正确。</p>}
    </details>
  );
}
