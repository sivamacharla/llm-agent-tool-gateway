#!/usr/bin/env bash
# Starts the demo and stops the container as soon as one part ends, so that the host replaces it.
set -euo pipefail
cd /app
printf '{"name":"llm-agent-tool-gateway","commit":"%s","startedAt":"%s","model":"none (rule-based planner)","data":"synthetic"}\n' \
  "${RENDER_GIT_COMMIT:-${COMMIT_SHA:-local}}" "$(date -u +%FT%TZ)" > /tmp/version.json
sed "s/__PORT__/$PORT/" demo/nginx.conf.template > /tmp/nginx.conf

# No key is set, so a rule-based planner takes the model's place. The two services stay separate
# processes: only the gateway gets the signing key, which is new on every start.
unset OPENAI_API_KEY
secret() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
client_secret="$(secret)"
GATEWAY_JWT_SECRET="$(secret)" GATEWAY_AGENT_CLIENT_SECRET="$client_secret" \
  uvicorn gateway.main:create_app --factory --host 127.0.0.1 --port 8001 --no-access-log &
api8001=$!
AGENT_CLIENT_SECRET="$client_secret" AGENT_GATEWAY_URL=http://127.0.0.1:8001 \
  uvicorn agent.main:create_app --factory --host 127.0.0.1 --port 8002 --no-access-log &
api8002=$!
# The port opens last, when the API can answer, so nobody sees a page that cannot load its data.
wait_for() { until (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; do kill -0 "$2" || exit 1; sleep 2; done; }
wait_for 8001 "$api8001"
wait_for 8002 "$api8002"
nginx -c /tmp/nginx.conf -g 'daemon off;' &
wait -n
