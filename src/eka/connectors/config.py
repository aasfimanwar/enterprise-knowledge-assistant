"""Which connector to build, from ``config/connectors.yaml`` plus secrets from the environment."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, SecretStr

from eka.config import PROFILES_DIR, Settings
from eka.connectors.base import Connector, ConnectorError
from eka.connectors.graph import FieldNames

CONNECTORS_CONFIG = PROFILES_DIR.parent / "connectors.yaml"
Kind = Literal["sharepoint", "s3", "sftp", "smb"]


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SharePointSection(_Section):
    mock: bool = False
    base_url: str
    token_url: str | None = None
    tenant_id: str
    client_id: str
    drive_id: str
    principal_map: Path
    page_size: int = 100
    fields: FieldNames = FieldNames()


class S3Section(_Section):
    endpoint: str
    insecure_http: bool = False
    bucket: str
    prefix: str = ""
    region: str = "us-east-1"


class SftpSection(_Section):
    host: str
    port: int = 22
    username: str
    root: str = ""
    known_hosts: Path


class SmbSection(_Section):
    host: str
    port: int = 445
    share: str
    username: str
    root: str = ""
    encrypt: bool = False


class ConnectorsConfig(_Section):
    sharepoint: SharePointSection | None = None
    s3: S3Section | None = None
    sftp: SftpSection | None = None
    smb: SmbSection | None = None


def load_connectors_config(path: Path = CONNECTORS_CONFIG) -> ConnectorsConfig:
    try:
        return ConnectorsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConnectorError(f"cannot read {path}: {exc}") from exc


def _need(value: SecretStr | None, name: str) -> SecretStr:
    if value is None or not value.get_secret_value().strip():
        raise ConnectorError(f"{name} is not set; add it to .env (never commit it)")
    return value


def build_connector(
    kind: Kind,
    settings: Settings,
    config: ConnectorsConfig,
    *,
    source: str | None = None,
    accept_new_host_key: bool = False,
    repo_root: Path | None = None,
) -> Connector:
    """A connector for one source. Its ``source`` name is part of every document id, so choose it
    once and keep it: changing it makes the next run treat every document as new."""
    from eka.connectors.remote import ManifestRemoteConnector

    root = repo_root or CONNECTORS_CONFIG.parent.parent
    if kind == "sharepoint":
        from eka.connectors.graph import (
            GraphClient,
            GraphSettings,
            PrincipalMap,
            SharePointConnector,
        )

        sp = _section(config.sharepoint, kind)
        graph = GraphSettings(
            base_url=sp.base_url,
            token_url=sp.token_url,
            tenant_id=sp.tenant_id,
            client_id=sp.client_id,
            drive_id=sp.drive_id,
            page_size=sp.page_size,
            mock=sp.mock,
            fields=sp.fields,
        )
        secret = _need(settings.graph_client_secret, "EKA_GRAPH_CLIENT_SECRET")
        mapping = PrincipalMap.load(
            sp.principal_map if sp.principal_map.is_absolute() else root / sp.principal_map
        )
        return SharePointConnector(GraphClient(graph, secret), mapping, source=source or kind)
    if kind == "s3":
        from eka.connectors.s3 import S3Client, S3Fs

        s3 = _section(config.s3, kind)
        access = _need(settings.s3_access_key, "EKA_S3_ACCESS_KEY").get_secret_value()
        client = S3Client(
            s3.endpoint,
            s3.bucket,
            access,
            _need(settings.s3_secret_key, "EKA_S3_SECRET_KEY"),
            region=s3.region,
            allow_http=s3.insecure_http,
        )
        return ManifestRemoteConnector(S3Fs(client, s3.prefix), source=source or kind)
    if kind == "sftp":
        from eka.connectors.sftp import SftpFs

        sftp = _section(config.sftp, kind)
        fs = SftpFs(
            sftp.host,
            sftp.username,
            port=sftp.port,
            password=_need(settings.sftp_password, "EKA_SFTP_PASSWORD"),
            root=sftp.root,
            known_hosts=sftp.known_hosts
            if sftp.known_hosts.is_absolute()
            else Path.cwd() / sftp.known_hosts,
            accept_new_host_key=accept_new_host_key,
        )
        return ManifestRemoteConnector(fs, source=source or kind)
    from eka.connectors.smb import SmbFs

    smb = _section(config.smb, kind)
    smb_fs = SmbFs(
        smb.host,
        smb.share,
        smb.username,
        _need(settings.smb_password, "EKA_SMB_PASSWORD"),
        port=smb.port,
        root=smb.root,
        encrypt=smb.encrypt,
    )
    return ManifestRemoteConnector(smb_fs, source=source or kind)


def _section[T](value: T | None, kind: str) -> T:
    if value is None:
        raise ConnectorError(f"config/connectors.yaml has no {kind} section")
    return value
