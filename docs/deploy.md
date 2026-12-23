# Deploying a demo

One small server, one public address with a TLS certificate, sign-in by tokens you sign yourself.
Nothing here has been run on a real server yet. Treat the first deployment as a rehearsal and fix
this file with what you learn. The reasoning is in ADR-029.

## What you decide first

| Decision | Suggested | Why |
|---|---|---|
| Where | An Oracle Cloud *Always Free* Arm VM | The only free host found that can run this whole stack (compose, Redis, files that survive restarts). Needs a card for verification. |
| Name | A domain you own, or `<ip-with-dashes>.sslip.io` | Caddy needs a name to get a certificate for. sslip.io is a third-party service; fine for a demo. |
| Sign-in | Tokens you mint with `eka auth mint` | No identity provider to run, and nobody can mint a token by asking the server. |
| Model | Gemini on its free tier, or generation off | See the privacy note in `docs/security.md` before using real documents. |

Facts to recheck on the day, because they have changed this year: the size of Oracle's free Arm
allowance (2 cores and 12 GB at the time of writing), whether idle instances are reclaimed (Oracle
reserves the right; upgrading the account to pay-as-you-go while staying inside the free limits is
the usual way to avoid it, and then you should set a budget alert), and the free model quota.

## 1. The server

1. Create an Always Free **VM.Standard.A1.Flex** instance, Ubuntu 24.04 (aarch64), 2 OCPU, 12 GB,
   with a public address, and an SSH key.
2. In the network's security list, allow inbound TCP **80** and **443** (and UDP 443) from anywhere.
3. Oracle's Ubuntu images also block them inside the machine. On the server:

       sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
       sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
       sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
       sudo apt-get install -y iptables-persistent && sudo netfilter-persistent save

4. Install Docker Engine and the Compose plugin from Docker's own apt repository (see Docker's
   install guide for Ubuntu), then `sudo usermod -aG docker $USER` and log in again.
5. `git clone` this repository on the server.

## 2. Keys, on your own computer

    mkdir secrets
    docker compose --profile tools run --rm cli auth keygen --out secrets

This writes `secrets/demo-signing-key.pem` (private; stays on your computer, is ignored by git) and
`secrets/demo-jwks.json` (public). Copy **only** `demo-jwks.json` to `secrets/` in the server's
copy of the repository.

## 3. Settings, on the server

Create `.env` in the repository root:

    EKA_DOMAIN=203-0-113-10.sslip.io          # the name people will open
    EKA_OIDC_ISSUER=https://203-0-113-10.sslip.io/issuer   # any text; must match when you mint
    EKA_GENERATION_MODE=live                  # or leave out to serve retrieval only
    EKA_GEMINI_API_KEY=...                    # only with generation live

## 4. Index and start

    docker compose --profile tools build cli
    docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
    docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build

The first ingest downloads the embedding model. Caddy gets the certificate on the first request,
which can take a minute.

## 5. Check it from outside

    curl -s -o /dev/null -w "%{http_code}\n" https://$EKA_DOMAIN/healthz            # 200
    curl -s -o /dev/null -w "%{http_code}\n" -X POST https://$EKA_DOMAIN/v1/query \
         -H 'Content-Type: application/json' -d '{"question":"x"}'                    # 401
    curl -s -o /dev/null -w "%{http_code}\n" https://$EKA_DOMAIN/metrics             # 404
    curl -s -o /dev/null -w "%{http_code}\n" https://$EKA_DOMAIN/dev-issuer/token    # 404

Then, on your computer, give a reviewer access for two days as one of the directory's users:

    docker compose --profile tools run --rm cli auth mint --user bob --hours 48 \
        --issuer https://203-0-113-10.sslip.io/issuer

and send them the token (a line of text) privately. They send it as `Authorization: Bearer <token>`.
Each directory user has different access, which is the point of the demo: ask the same question as
two users and compare.

## Running it

- **Logs**: `docker compose -f deploy/docker-compose.prod.yml logs -f api`.
- **Metrics**, from the server only: `docker compose -f deploy/docker-compose.prod.yml exec api python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/metrics').read().decode())"`.
- **Audit trail**: `docker compose --profile tools run --rm cli audit verify`. Write the printed head
  hashes somewhere that is not this server. `eka audit summary` shows outcomes and estimated cost.
- **New documents**: stop the API (`... stop api`), run the ingest command, start it again. The
  cache clears itself because the index version changes.
- **Update**: `git pull`, then the `up -d --build` command again.
- **Take someone's access away early**: tokens cannot be recalled, so keep them short. To cut
  everyone off now, make a new key (`auth keygen --out secrets-new`), replace `secrets/demo-jwks.json`
  on the server, and restart the API.
- **Back up**: `data/audit/` (and the head hashes), `.env`. The index can be rebuilt from the corpus.
- **Remove it**: `docker compose -f deploy/docker-compose.prod.yml down -v`, delete the VM.

## Known weak points of this setup

- One server, one process: if it dies, the demo is down until you restart it.
- Free-tier model quota is shared by everyone who has a token; the per-user limit is 20 a minute.
- The audit trail's newest records can be removed without it showing, unless you keep the head hash.
- Nobody has deployed this yet. Expect a surprise or two.
