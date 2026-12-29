# AI Governance Notes

This page states what the Corrective RAG Assistant is for, what it does with
data, and what controls exist. It describes the code as it is today. Items
under [Not yet in place](#not-yet-in-place) are gaps, not features.

## Intended use

- Answering questions about documents that the signed-in user uploaded
  (PDF, text and similar files), with citations to the source chunks.
- A learning and portfolio project. It has not been assessed for production
  use with sensitive or regulated data.

## Out of scope

Do not use it for medical, legal, financial or safety-critical decisions, for
decisions about people (hiring, credit, discipline), or for documents you are
not allowed to process with a third-party AI service.

## Data handling

| Data | Where it goes | How long |
|---|---|---|
| Uploaded documents | Per-user folder on the server; text chunks and embeddings in Chroma | Until the user deletes the document |
| Questions, answers, citations | MySQL (chat sessions and messages) | Until the user clears the session |
| Prompt text (question, retrieved chunks, history) | The configured LLM: local Ollama, **Amazon Bedrock** (default region `ap-southeast-2`) or **OpenAI** | Handled by the provider under its own terms |
| Answer feedback (thumbs up/down) | MySQL (`answer_feedback`) | Until the user deletes their data |
| Audit log (who did what, model ID, question hash) | MySQL (`audit_log`) | Kept after data deletion, as a record that it happened |
| Answer cache (answers to repeated questions with no chat history) | Server memory only, per user | 1 hour by default, cleared on restart, on a thumbs-down, on document changes and on "Delete my data" |
| Passwords | Hashed (bcrypt) in MySQL | Until the account is removed |

- With `LLM_PROVIDER=bedrock`, document text leaves the server and is sent to
  AWS. With `openai`, or `LLM_FALLBACK=openai` while Ollama is not reachable, it
  is sent to OpenAI. With `ollama` and no fallback, it stays on the machine.
- Documents and indexes are isolated per user; one user's search cannot return
  another user's chunks.
- Accounts are created by an admin only.

## Controls in place

| Risk | Control |
|---|---|
| Unauthorised access | JWT login with expiry and revocation, admin-created accounts, login rate limiting |
| Cross-user data leak | Per-user folders, per-user vector filter and per-user BM25 index |
| Prompt injection from documents | Sanitising, fenced untrusted text and explicit data-only rules (`src/prompt_safety.py`) |
| Made-up answers | Relevance grading, context-only prompt, groundedness check, decline when nothing relevant is found |
| Unverifiable answers | Source citations on every answer |
| Over-trust by users | Notice under the chat box that answers are AI-generated and can be wrong |
| No record of who did what | Audit log table (`audit_log`): logins (success and failure), chats, uploads, deletions, session clears and account creation, with user, time, model ID and a hash of the question (never the question text) |
| Injection phrasing in a question | Input guard: invisible characters removed, common patterns flagged and audited (blocking is optional) |
| Prompt injection that succeeds, or a prompt or secret leak | Output guard: canary string, app-secret check, image and link removal, credential redaction; each action is audited |
| One account running up cost | Per-user `/chat` limits (10 a minute and 200 a day by default, configurable); a rejected request is logged once a minute |
| Wrong answers go unnoticed | Thumbs up/down on every answer, stored per answer for review |
| Right to delete | "Delete my data" removes the user's files, vector index, BM25 index, chats, document records and feedback in one action (the login account and audit log remain) |
| Quality drift | 50-question retrieval benchmark and RAGAS answer evaluation |

## Known limitations

- The model can still give a wrong or incomplete answer, including when the
  groundedness check passes. That check is performed by an LLM and is not a
  guarantee.
- A red-team run against the default settings on a 3B local model got 4 of 10 poisoned-document or question injections through (see the README). Treat uploaded documents as untrusted.
- Prompt-injection defences reduce risk; they cannot prove safety, especially
  with small local models.
- Answers are only as good as the uploaded documents.
- Rate limits are per process and reset on restart.

## Not yet in place

| Gap | Planned step |
|---|---|
| The audit log has no viewer, export or retention limit | Add an admin-only endpoint and a clean-up policy |
| Feedback has no viewer or report | Add an admin-only summary of down-voted answers |
| "Delete my data" keeps the login account | Add account deletion and a rule for old audit rows |
| No automatic detection or redaction of personal data in uploads | Add a check or a warning at upload time |
| No record of prompt and threshold changes | Keep a change log (the model ID is already recorded with each chat) |
| Chat limits are per process and no AWS spending alert exists | Add an AWS Budget alert; use shared storage for limits if more than one worker runs |
| No formal risk assessment | Review against a framework such as NIST AI RMF |

## Ownership

The repository owner is responsible for model and prompt changes, for
reviewing evaluation results before a release, and for answering data
requests. Record changes to the model, prompts and thresholds in the commit
history.
