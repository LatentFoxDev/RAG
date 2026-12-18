export interface Project {
  id: string;
  title: string;
  question: string;
  scope: string;
  archived: boolean;
  demo?: boolean;
  created_at: string;
  updated_at: string;
}
export interface Document {
  id: string;
  project_id: string;
  title: string;
  url: string;
  authors: string[];
  year: number | null;
  kind: string;
  content: string;
  created_at: string;
  metadata: Record<string, unknown>;
}
export interface EvidenceSpan {
  start: number;
  end: number;
  offset_basis: string;
  match_count: number;
}
export interface Evidence {
  document_id: string;
  chunk_id?: string;
  quote: string;
  locator: string;
  chunk_span?: EvidenceSpan;
  source_id?: string;
}
export interface VisualReference {
  source_id: string;
  document_id: string;
  page_number: number;
  title: string;
  locator: string;
  pdf_sha256: string;
  image_sha256: string;
}
export interface PageTextEvidence {
  chunk_id: string;
  locator: string;
  quote: string;
  section_path?: string[];
}
export interface AnswerSource {
  source_id: string;
  document_id: string;
  title: string;
  locator: string;
  kind: 'chunk' | 'page_image' | 'page_text';
  text: string;
  chunk_id?: string;
  page_number?: number;
  pdf_sha256?: string;
  image_sha256?: string;
  section_path?: string[];
  text_evidence?: PageTextEvidence[];
}
export interface RetrievalAnswer {
  snapshot_id: string;
  answer: string;
  citations: Evidence[];
  visual_references?: VisualReference[];
  verification?: { status: ClaimStatus; reason: string };
  used_sources: AnswerSource[];
  answer_trace?: {
    source_count?: number;
    image_count?: number;
    model?: string;
    retrieval_reused?: boolean;
  };
}
export type RetrievalMode = 'bm25' | 'vector' | 'rrf';
export interface RetrievedChunk {
  id: string;
  document_id: string;
  title: string;
  text: string;
  locator: string;
  score: number;
  bm25_rank?: number | null;
  semantic_rank?: number | null;
  bm25_score?: number | null;
  semantic_score?: number | null;
  fusion_score?: number | null;
}
export interface RetrievalTrace {
  mode: RetrievalMode;
  corpus_chunks: number;
  candidate_count: number;
  document_count: number;
  elapsed_ms: number;
  warnings: string[];
}
export type ClaimStatus = 'supported' | 'partial' | 'contradicted' | 'insufficient' | 'unreviewed';
export interface Claim {
  id: string;
  project_id: string;
  run_id: string;
  text: string;
  status: ClaimStatus;
  reason: string;
  evidence: Evidence[];
  reviewed_by: 'model' | 'human' | 'none';
  created_at: string;
}
export interface ClaimReviewContext {
  claim: Claim;
  review_token: string;
  sources: {
    evidence_index: number;
    evidence: Evidence;
    available: boolean;
    citation_valid: boolean;
    title: string;
    source_scope: string;
    full_chunk_text: string;
    position_ambiguous: boolean;
  }[];
}
export interface ClaimEvidenceAudit {
  id: string;
  project_id: string;
  claim_id: string;
  claim_text: string;
  claim_fingerprint: string;
  reviewed_by: 'model';
  status_scope: 'per_evidence';
  model: string | null;
  current: boolean;
  created_at: string;
  assessments: {
    evidence_index: number;
    status: Exclude<ClaimStatus, 'unreviewed'>;
    reason: string;
    evidence: Evidence;
    source_scope: string;
    source_title: string;
    position_ambiguous: boolean;
  }[];
}
export type MemoryKind = 'context' | 'decision' | 'finding' | 'question';
export interface Memory {
  id: string;
  project_id: string;
  kind: MemoryKind;
  content: string;
  status: 'active' | 'proposed' | 'superseded';
  source_ids: string[];
  supersedes_id: string | null;
  created_at: string;
  conflicts?: { memory_id: string; reason: string }[];
}
export interface Report {
  id: string;
  project_id: string;
  run_id: string;
  title: string;
  body: string;
  version: number;
  created_at: string;
  metadata: Record<string, unknown>;
}
export interface Conversation {
  id: string;
  project_id: string;
  title: string;
  updated_at: string;
  pending_snapshot_id?: string | null;
}
export interface Message {
  conversation_id?: string | null;
  snapshot_id?: string;
  id: string;
  project_id: string;
  role: string;
  content: string;
  citations: Evidence[];
  visual_references?: VisualReference[];
  answer_trace?: {
    image_count: number;
    model?: string;
    retrieval?: { visual_used: boolean; warnings: string[]; multimodal_rerank?: { status: string } };
  };
  verification?: {
    status: 'supported' | 'partial' | 'contradicted' | 'insufficient';
    reason: string;
  };
  created_at: string;
}
export interface Experiment {
  id: string;
  project_id: string;
  title: string;
  hypothesis: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
  notes: string;
  created_at: string;
}
export interface Workspace {
  project: Project;
  documents: Document[];
  claims: Claim[];
  memories: Memory[];
  reports: Report[];
  experiments: Experiment[];
  messages: Message[];
  conversations?: Conversation[];
  comparisons?: Comparison[];
}
export type ComparisonField =
  'research_question' | 'method' | 'datasets' | 'experimental_setup' | 'metrics' | 'limitations';
export interface Comparison {
  id: string;
  project_id: string;
  created_at: string;
  question: string;
  fields: ComparisonField[];
  documents: {
    id: string;
    title: string;
    kind: string;
    source_scope: string;
    sha256: string;
    provided_chunks: number;
    total_chunks: number;
    truncated: boolean;
  }[];
  cells: {
    document_id: string;
    field: ComparisonField;
    value: string;
    status: 'reported' | 'not_found' | 'insufficient';
    conditions: string;
    reason: string;
    citations: Evidence[];
  }[];
  differences: {
    field: ComparisonField;
    summary: string;
    conditions: string;
    status: 'model_assessed' | 'insufficient';
    citations: Evidence[];
  }[];
  warnings: string[];
  usage: { model_calls: number; tokens_used: number };
}
export interface Settings {
  model_configured: boolean;
  answer_model_configured?: boolean;
  local_answer_model_name?: string;
  visual_answer_configured?: boolean;
  model_name: string;
  model_base_url: string;
  search_provider: string;
  search_configured: boolean;
  embedding_model?: string;
  embedding_note?: string;
  ranker_loaded: boolean;
  ranker_error?: string | null;
  multimodal_reranker_configured?: boolean;
  multimodal_reranker_remote?: boolean;
  api_token_required: boolean;
  capabilities: Record<string, unknown>;
}
export interface Paper {
  title: string;
  url: string;
  authors: string[];
  year: number | null;
  abstract: string;
  doi?: string;
}
export interface Audit {
  id: string;
  action: string;
  entity_id: string;
  before: unknown;
  after: unknown;
  created_at: string;
}
export type View = 'documents' | 'chat' | 'settings';
