# Connectors

Four sources feed the same pipeline: SharePoint (Microsoft Graph), an S3-compatible bucket, an SFTP
server and an SMB share. Each yields documents with an access list. A document without a usable
access list is never indexed. See ADR-026 for why.

Endpoints and user names are in `config/connectors.yaml`. Secrets come from `.env`
(`EKA_GRAPH_CLIENT_SECRET`, `EKA_S3_ACCESS_KEY`, `EKA_S3_SECRET_KEY`, `EKA_SFTP_PASSWORD`,
`EKA_SMB_PASSWORD`). Leave them blank to use the test servers' development values.

## Try one against its test server

Run the cli next to one test server at a time. Replace `sharepoint` with `s3`, `sftp` or `smb`.

    docker compose --profile tools build cli
    docker compose --profile connector-sharepoint up -d
    docker compose --profile tools run --rm cli connectors list --from sharepoint
    docker compose --profile tools run --rm cli ingest --from sharepoint --source-name synthetic

- `connectors list` shows what would be indexed and who could read it, without indexing anything.
- **S3** needs the corpus uploaded first: `... cli connectors seed-s3`.
- **SFTP** needs you to trust the server's key once: add `--accept-new-host-key` to `list` or
  `ingest`. The key is saved in `data/sftp_known_hosts`. The test server makes a new key whenever
  its container is recreated; delete that file after `docker compose down`.
- `--source-name` is part of every document id. Pick it once. Use `synthetic` to get the same ids as
  the local index. A new name makes the next run treat every document as new.
- Stop the server with `docker compose --profile connector-sharepoint down`.

## What each source uses for access

| Source | Access list comes from |
|---|---|
| SharePoint | The file's Graph permissions: explicit users and groups named in the principal map |
| S3, SFTP, SMB | `manifest.jsonl` at the root of the share (same format as the local corpus) |

**For S3, SFTP and SMB, whoever can write `manifest.jsonl` decides who can read every document.**
Make it writable only by administrators.

## SharePoint against a real tenant

Not run against a live tenant yet. To try it:

1. Register an app in Entra, grant it application permission to read the site (prefer
   `Sites.Selected` and grant it that one site) and create a client secret.
2. Add a Department and a Sensitivity column to the document library (names configurable under
   `sharepoint.fields`), and fill them in. Files without both are skipped.
3. In `config/connectors.yaml` set `mock: false`, `base_url: https://graph.microsoft.com/v1.0`, remove
   `token_url`, and set `tenant_id`, `client_id` and `drive_id`.
4. Write a principal map (copy `config/sharepoint-principals.mock.yaml`): each Entra group object id
   or SharePoint group login name on the left, the principal it means on the right, such as
   `group:hr`. Groups not listed grant nothing.
5. Put the secret in `.env`, run `connectors list --from sharepoint` and read the counts before
   indexing.

Check these against the real service: that app-only sign-in sees the complete permission list
(Microsoft notes callers may see only some permissions), that your tenant's role names are
`read`, `write` or `owner`, and that nothing readable by everyone is missing from the map.

## Rules every connector follows

- No access list, no indexing.
- A listing that fails part way raises an error and the index is left exactly as it was.
- A file the server no longer has is removed from the index on the next run.
- Files over 50 MB are refused. Paths with `..`, a leading `/` or a backslash are refused.
