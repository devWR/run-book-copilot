import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "infra"

# Built-in Azure role definition ids are public and not secrets.
ACR_PULL = "7f951dda-4ed3-4680-a7ca-43fe172d538d"
KEY_VAULT_SECRETS_USER = "4633458b-17de-408a-b874-0445c86b69e6"


def _text(rel: str) -> str:
    return (INFRA / rel).read_text()


def _committed_infra_files() -> list[Path]:
    return [
        p
        for p in INFRA.rglob("*")
        if p.is_file()
        and p.suffix in {".bicep", ".bicepparam", ".md"}
        and not p.name.endswith(".local.bicepparam")
    ]


def test_foundation_files_exist() -> None:
    for rel in [
        "foundation.bicep",
        "foundation.example.bicepparam",
        "modules/logs.bicep",
        "modules/registry.bicep",
        "modules/keyvault.bicep",
        "modules/identity.bicep",
        "modules/environment.bicep",
        "modules/roles.bicep",
    ]:
        assert (INFRA / rel).is_file(), rel


def test_no_secret_outputs() -> None:
    for path in INFRA.rglob("*.bicep"):
        for line in path.read_text().splitlines():
            if line.startswith("output"):
                assert not re.search(r"listKeys|listCredentials|password|secret", line, re.I), (
                    path,
                    line,
                )


def test_key_vault_uses_rbac() -> None:
    assert "enableRbacAuthorization: true" in _text("modules/keyvault.bicep")


def test_registry_admin_disabled() -> None:
    assert "adminUserEnabled: false" in _text("modules/registry.bicep")


def test_roles_cover_pull_and_secrets_user() -> None:
    text = _text("modules/roles.bicep")
    assert ACR_PULL in text
    assert KEY_VAULT_SECRETS_USER in text


def test_foundation_example_params_use_foundation() -> None:
    assert "using './foundation.bicep'" in _text("foundation.example.bicepparam")


def test_no_secret_looking_values() -> None:
    guid = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    markers = ["AccountKey=", "sk-", "-----BEGIN"]
    for path in _committed_infra_files():
        text = path.read_text()
        found = {g.lower() for g in guid.findall(text)} - {ACR_PULL, KEY_VAULT_SECRETS_USER}
        assert not found, (path, found)
        real = [m for m in email.findall(text) if not m.endswith("@example.com")]
        assert not real, (path, real)
        for marker in markers:
            assert marker not in text, (path, marker)


def test_containerapp_uses_user_assigned_identity() -> None:
    assert "UserAssigned" in _text("modules/containerapp.bicep")


def test_containerapp_secrets_are_key_vault_references() -> None:
    text = _text("modules/containerapp.bicep")
    assert "keyVaultUrl" in text
    assert "identity: identityId" in text
    assert not re.search(r"secrets:.*\bvalue:", text, re.S)


def test_containerapp_scale_defaults() -> None:
    text = _text("modules/containerapp.bicep")
    assert "param minReplicas int = 0" in text
    assert "param maxReplicas int = 1" in text


def test_containerapp_supports_additional_ports() -> None:
    assert "additionalPortMappings" in _text("modules/containerapp.bicep")


def test_containerapp_ip_restrictions_allow_only_listed_ranges() -> None:
    text = _text("modules/containerapp.bicep")
    assert "ipSecurityRestrictions" in text
    assert "action: 'Allow'" in text


def test_containerjob_is_manual_with_timeout() -> None:
    text = _text("modules/containerjob.bicep")
    assert "triggerType: 'Manual'" in text
    assert "replicaTimeout" in text
    assert "UserAssigned" in text
    assert "keyVaultUrl" in text
