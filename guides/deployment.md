# Deployment (AWS with Amazon Bedrock)

[Back to the README](../README.md)

The app runs on a single EC2 server, with Amazon Bedrock in place of Ollama:

```text
Browser ──HTTPS──> Nginx ─┬─ /      -> frontend files
                          └─ /api/  -> FastAPI (systemd service)
                                        ├─ Amazon Bedrock (through an IAM role)
                                        ├─ MariaDB (same server)
                                        └─ Chroma and uploaded files (on disk)
```

- **LLM:** set `LLM_PROVIDER=bedrock`. The default model is Amazon Nova Lite.
- **Runs on the server:** embeddings, reranking, MariaDB and Chroma.
- **Sent to Bedrock:** questions, chat history, retrieved document text and
  generated answers.
- **Cost:** AWS Free Tier credits can help, but this is not free indefinitely. The
  server, storage, public IP and Bedrock tokens are billable. Check current AWS
  pricing for your account and set a budget alert.

**Server setup in brief:** an Ubuntu EC2 instance with an IAM role that may call
the chosen model; MariaDB on the same server; Uvicorn as a systemd service with
one worker; Nginx serving the frontend and proxying `/api/`; and HTTPS with
Certbot. Only ports 80 and 443 are public, with SSH limited to your own IP. Check
that the model is available in your region before you start.

### Automatic deployment (optional)

The `deploy` job in [tests.yml](../.github/workflows/tests.yml) can update the server
after the tests pass on `main` (a push or a manual run, never a pull request):

```text
push to main -> pytest -> sign in to AWS (OIDC) -> Systems Manager -> deploy/update.sh
```

[deploy/update.sh](../deploy/update.sh) fast-forwards the server to the tested commit,
installs packages, updates the frontend, restarts the service and waits for
`/health/ready`. The design needs no inbound SSH from GitHub and no stored AWS
keys.

One-time AWS setup:

1. Give the server's IAM role `AmazonSSMManagedInstanceCore`.
2. Add GitHub as an OpenID Connect identity provider in IAM.
3. Create a separate role that only this repository's `main` branch can assume. It
   needs `ssm:SendCommand` for `AWS-RunShellScript` on this one instance, and
   `ssm:GetCommandInvocation`.

The job is skipped until the `AWS_ROLE_ARN` repository variable exists. Add these
three variables:

| Variable | Value |
|---|---|
| `AWS_ROLE_ARN` | IAM role that GitHub is allowed to assume |
| `AWS_REGION` | Region of the server |
| `EC2_INSTANCE_ID` | Instance to update |

- The server must be running, otherwise the deployment fails.
- There is no automatic rollback, and the site is briefly unavailable on restart.
- Anyone who can push to `main` can run commands on the server.

### Manual update

On the server:

```bash
cd /home/ubuntu/rag-learning
git pull
.venv/bin/pip install -r requirements.txt
sudo cp -r frontend/. /var/www/rag/
sudo sed -i 's|^const API_BASE_URL = .*|const API_BASE_URL = "/api";|' /var/www/rag/js/app.js
sudo systemctl restart rag
sleep 30
curl http://127.0.0.1:8000/health/ready
```

If the `torch` version in `requirements.txt` has changed, first install that
version from the CPU package index
(`https://download.pytorch.org/whl/cpu`).
