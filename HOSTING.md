# Free Flask hosting and testing

## What changed

- `Dockerfile`: packages the existing dashboard, Flask backend, inference script,
  and the checkpoint already used by `dashboard/server.py`. Installs CPU-only PyTorch,
  OpenCV's system libraries, and a Gunicorn web server. The model and detection
  algorithm are unchanged.
- `requirements-hosting.txt`: adds Gunicorn to the existing dependencies.
- `.dockerignore`: allows only the files needed by the web service into its
  build context, excluding unrelated training outputs, datasets, and local files.
- `render.yaml`: defines one Docker web service on Render's Free plan, with
  `/api/health` as its health-check URL. Disables SLURM for the cloud service.
- `dashboard/server.py`: limits the whole upload request to 50 MiB, returns JSON for an
  oversized upload, gives uploads unique filenames, and allows only one model
  job at a time. Another upload receives HTTP 429 while a job is running. A
  second web thread remains available for health checks and page requests.
  Corrects the missing-model error and disables the local development debugger.
- `tests/test_hosting.py`: checks the web changes with mocked inference. These
  tests do not load the trained model or establish its accuracy or resource use.

## 1. Understand the zero-cost limit

Render's Free compute plan currently has **512 MB RAM and 0.1 CPU**. This may be
insufficient to load PyTorch and process a video. A working homepage or a healthy
`/api/health` response does not prove that inference works.

Keep the Free plan. If inference fails for lack of memory, do not buy an upgrade
to complete this guide: the zero-cost requirement would no longer be met.
The hosted video test below is required before accepting this hosting choice.

No account, purchase, Git commit, push, or deployment is performed by these files.

## Checks completed in this checkout

- Seven web tests passed using Flask 3.1.3 with mocked inference.
- Gunicorn 26.2.0 started locally with the configured worker/thread settings;
  its homepage and `/api/health` responded successfully over HTTP.
- Dashboard JavaScript passed `node --check`; Git's whitespace check passed.
- Render YAML was parsed and checked for Docker, the Free plan, and the health
  endpoint; the configured checkpoint is present and tracked in Git.
- Docker is not installed in this environment. The container build, Linux model
  runtime, real video inference, and Render deployment remain unverified.

## 2. Check the files in GitHub

Open a terminal in the project folder. Review the changes first:

```bash
git diff -- dashboard/server.py
git status --short
```

Confirm the required checkpoint is tracked:

```bash
git ls-files --error-unmatch models/shahed_n_fall26/weights/shahed_n_fall26.pt
```

That command should print the model path. Confirm the actual checkpoint is present in the remote
repository as well; a missing file or unresolved Git LFS pointer will not work.

When ready, commit and push the hosting changes to your team's deployment branch:

```bash
git add Dockerfile .dockerignore requirements-hosting.txt render.yaml dashboard/server.py HOSTING.md tests/test_hosting.py
git commit -m "Prepare Flask dashboard for free hosting"
git push
```

If your team uses pull requests, follow its normal review process before deploying.
Do not include private videos, credentials, or unrelated files in this commit.

## 3. Optional local web checks

These lightweight tests require Flask, but not PyTorch or the model dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install flask
python -m unittest discover -s tests -p 'test_hosting.py' -v
```

Expected: seven passing tests. Upload processing is mocked in this command.

## 4. Deploy on Render

1. Sign in at https://dashboard.render.com/ using your GitHub account.
2. Select **New > Blueprint**.
3. Connect the repository containing these files. Grant access to that repository
   if prompted; a private repository does not need to become public.
4. Select the branch containing the hosting changes. Keep the Blueprint path as
   `render.yaml` in the repository root.
5. Review the proposed service. It must use Docker and the **Free ($0)** compute
   plan. Do not add paid disks, databases, domains, or other paid services.
6. Apply/create the Blueprint and wait for the image build and deployment.
   Installation downloads large model-runtime dependencies, so the first build
   may take several minutes. Watch the build logs for errors.
7. Open the service page and copy the assigned `https://...onrender.com` URL.
   Use Render's provided domain; buying a domain is unnecessary.

The Docker image supplies its own start command. Do not replace it with
`python dashboard/server.py`. Gunicorn listens on Render's `PORT` value and imports
`server:app` from the `dashboard/` folder, bypassing the local Flask development server.

## 5. Verify startup

Open the website URL. The existing dashboard should appear.

Then append `/api/health` to the URL. Expected response:

```json
{
  "ok": true,
  "model_exists": true,
  "model": "models/shahed_n_fall26/weights/shahed_n_fall26.pt"
}
```

This checks only the web application and checkpoint's presence, not model loading.

## 6. Verify video upload and processing

1. Start with a short, non-sensitive video, preferably 5-10 seconds and well below
   the 50 MiB request limit.
2. Click **Open video**, select the file, and confirm playback works.
3. Click **Run model** and wait for a result or a clear error.
4. Confirm the results correspond to the selected video. A legitimate video with
   no detections can produce an empty result; that alone is not a hosting failure.
5. Confirm playback and the review/export controls work after processing finishes.
6. Inspect Render's runtime logs for exceptions, worker exits, or memory failures.
7. Test from a second device using the public URL. Your laptop's local Python
   server does not need to be running.
8. Have the second device submit a video while one is processing. It should get
   a busy message, then work when retried after the first job finishes.

Only mark the deployment successful when a real uploaded video finishes
processing and its results are displayed from the hosted application.

## 7. Troubleshooting

| Symptom | What to check |
| --- | --- |
| Docker build cannot copy the model | Check the exact model path on the selected GitHub branch. |
| `model_exists` is false | Verify the checkpoint was included in the deployed image. |
| HTTP 413 / upload too large | Use a smaller video; the limit includes multipart request overhead. |
| HTTP 429 / another video is processing | Wait for the current job, then retry. |
| Homepage works but processing fails with memory errors or exit 137 | The free instance may lack RAM. An unexplained kill alone is not proof; inspect logs. |
| HTTP 502/504, a worker timeout, or a disconnected request | Inspect logs; synchronous processing may exceed host or client limits. |
| Video will not play | Try a browser-compatible MP4; codec support depends on the browser. |
| First visit takes time to load | Free instances sleep after 15 minutes without traffic. |
| Previous uploads disappear | Free-instance storage is temporary and resets on restart, redeploy, or sleep. |

The Gunicorn timeout is a worker setting; it does not guarantee that Render's
proxy or a browser will wait for a long-running request. This is not a background
job system, and leaving the page does not reliably cancel processing.

## Demo boundaries

This is a limited demonstration setup. It has no login, per-user authorization,
rate limiting, or automatic cleanup of successful uploads. Uploaded videos are
served at their generated URLs, so use non-sensitive material. Disk usage can
grow until the service restarts; redeploying clears temporary uploads and results.
Export results you need before a restart. Do not advertise it as a secured,
unlimited, multi-user production service.

## Hosting documentation

- Flask deployment: https://render.com/docs/deploy-flask
- Blueprint configuration: https://render.com/docs/blueprint-spec
- Compute capacity: https://render.com/docs/compute-plans
- Free-service limits: https://render.com/docs/free
