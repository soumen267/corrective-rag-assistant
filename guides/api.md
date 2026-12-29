# API Endpoints

[Back to the README](../README.md)

All endpoints except `/health`, `/health/ready` and `/auth/login` require
`Authorization: Bearer <token>`. Tokens expire after 1 hour. Login allows 5 failed
attempts per client per 15 minutes.

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | no | Liveness check |
| GET | `/health/ready` | no | MySQL, Chroma and the LLM backend (for Bedrock, only that AWS credentials are found) |
| POST | `/auth/login` | no | Get a JWT |
| POST | `/auth/logout` | yes | Revoke the current token |
| GET | `/auth/me` | yes | Current account |
| POST | `/auth/users` | admin | Create a user |
| POST | `/chat` | yes | Ask a question (rate limited). The reply includes a `message_id` for feedback |
| POST | `/chat/stream` | yes | Same request, limits and checks as `/chat`, replying as JSON lines: `status` for each step, then one `result` or `error`. The answer arrives whole, after the checks. The `[REQUEST]` log line times only the first reply; the audit row has the full time |
| POST | `/feedback` | yes | Rate one of your answers `up` or `down` |
| GET | `/documents` | yes | List your documents |
| POST | `/documents` | yes | Upload and index a document (max 10 MB) |
| DELETE | `/documents` | yes | Delete a document and its chunks |
| DELETE | `/sessions/{session_id}` | yes | Clear conversation history |
| DELETE | `/account/data?confirm=true` | yes | Delete all of your documents, indexes, chats and feedback |

```bash
# 1. Log in
curl -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "YOUR_PASSWORD"}'

# 2. Ask a question
curl -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "What does Laravel middleware do?"}'
```
