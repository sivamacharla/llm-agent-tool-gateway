# Public demo

One container that runs the whole demo on a free host with 512 MB of memory.

- **What is inside:** The tool gateway and the agent as two separate processes, and the web app, behind nginx. SQLite in memory.
- **Model:** **No language model runs.** The project's rule-based planner takes its place. The policy, the gateway, the approvals and the audit log are the real code.
- **Data:** synthetic. Nothing is stored; every restart begins with the same data.
- **Switched off:** The gateway's token and tool endpoints, which only the agent needs. The console hides text written by other visitors. nginx refuses these requests before they reach the API, and limits how often a visitor can call it.

```bash
docker build -f demo/Dockerfile -t agent-demo .
docker run --rm -p 8080:8080 --memory 512m --cpus 0.1 agent-demo      # http://localhost:8080
python demo/smoke.py http://localhost:8080
```

`/version.json` shows the commit that is running.

## Deploy

`render.yaml` describes the service. In the Render dashboard, choose **New > Blueprint**, select this repository and
apply. The free plan sleeps after 15 minutes without visitors, and the next visit then takes a minute or two to load.
After a deploy, run the **demo** workflow on GitHub with the public address to check it from outside.
