import type { Conversation, Document, EvidenceSpan, Settings, View, Workspace } from './types';
export interface ViewProps {
  workspace: Workspace;
  settings: Settings | null;
  busy: string;
  perform: (key: string, task: () => Promise<unknown>, success?: string) => Promise<boolean>;
  refresh: () => Promise<void>;
  navigate: (view: View) => void;
  openDocument: (id: string, quote?: string, locator?: string, span?: EvidenceSpan) => void;
}
export interface DocumentSelection {
  document: Document;
  quote?: string;
  locator?: string;
  span?: EvidenceSpan;
}

export interface ConversationContext {
  current?: Conversation;
  legacy: boolean;
  ensureId: () => Promise<string | undefined>;
  onRetrieved: (conversation: Conversation) => void;
}
