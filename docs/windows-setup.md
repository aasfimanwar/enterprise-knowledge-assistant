# Windows setup (8 GB laptop)

Windows version and Docker status still need confirming on the dev machine. These steps assume
Docker Desktop with the WSL 2 backend.

## 1. Cap WSL2 memory

Create `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=3GB
processors=4
```

Then run `wsl --shutdown` in PowerShell and restart Docker Desktop. Windows and the IDE keep the
rest of the RAM. Check usage with `docker stats --no-stream` while the stack is up.

## 2. Tools

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
uv python install 3.12
```

## 3. Project

```powershell
uv sync
uv run pytest
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

## 4. One-command start

```powershell
docker compose --profile core up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/healthz
docker compose --profile core down
```

## 5. Running rules for this machine

- Start only the profiles the current phase needs. Never run several connector profiles together.
- FULL model profile (`EKA_PROFILE=full`) runs alone, with other services stopped.
- Ollama stays off unless a phase explicitly needs it, and never alongside Docker and evals.
- Run evals sequentially and record peak memory in `RESULTS.md`.
