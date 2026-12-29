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


def _module_block(text: str, symbol: str) -> str:
    match = re.search(rf"^module {symbol} .*?^}}$", text, re.S | re.M)
    assert match, symbol
    return match.group(0)


def test_allowed_ip_ranges_required_and_non_empty() -> None:
    text = _text("apps.bicep")
    assert re.search(r"@minLength\(1\)\nparam allowedIpRanges array\n", text)


def test_only_api_is_external() -> None:
    text = _text("apps.bicep")
    assert text.count("ingress: 'external'") == 1
    assert "ingress: 'external'" in _module_block(text, "api")


def test_all_apps_and_jobs_declared() -> None:
    text = _text("apps.bicep")
    for name in [
        "lgtm",
        "postgres",
        "payments",
        "orders",
        "frontend",
        "api",
        "mcp-runbook-search",
        "mcp-telemetry",
        "ingestion",
        "loadgen",
        "fault",
    ]:
        assert f"name: '{name}'" in text, name


def test_api_has_no_mcp_urls() -> None:
    block = _module_block(_text("apps.bicep"), "api")
    assert "MCP" not in block
    assert "TELEMETRY_" not in block


def test_fault_token_is_never_a_job_argument() -> None:
    text = _text("apps.bicep")
    for args in re.findall(r"args:\s*\[.*?\]", text, re.S):
        assert "FAULT_ADMIN_TOKEN" not in args
    assert "secretRef: 'fault-admin-token'" in _module_block(text, "faultJob")


def test_cloud_apps_report_prod_environment_and_version() -> None:
    text = _text("apps.bicep")
    assert "name: 'DEPLOYMENT_ENVIRONMENT'" in text
    assert "value: 'prod'" in text
    assert "SERVICE_VERSION" in text


def test_apps_params_have_no_secret_values() -> None:
    for line in _text("apps.bicep").splitlines():
        # keyVaultName is the vault's name, not a value from it.
        if line.startswith("param ") and "keyVaultName" not in line:
            assert not re.search(r"key|password|token|secret", line.split()[1], re.I), line


def test_apps_example_params() -> None:
    text = _text("apps.example.bicepparam")
    assert "using './apps.bicep'" in text
    assert "param allowedIpRanges" in text


def test_build_script_builds_all_five_images() -> None:
    text = (ROOT / "scripts/build_images.sh").read_text()
    for image, dockerfile in [
        ("api", "api/Dockerfile"),
        ("ingestion", "ingestion/Dockerfile"),
        ("demo", "demo_system/Dockerfile"),
        ("mcp-runbook-search", "mcp_servers/runbook_search/Dockerfile"),
        ("mcp-telemetry", "mcp_servers/telemetry/Dockerfile"),
    ]:
        assert f"{image} {dockerfile}" in text, image


def test_build_script_fails_fast_and_checks_arguments() -> None:
    text = (ROOT / "scripts/build_images.sh").read_text()
    assert "set -euo pipefail" in text
    assert "usage:" in text.lower()


def test_infra_readme_has_required_sections() -> None:
    text = _text("README.md")
    for needle in [
        "Container Apps runbook",
        "Bicep primer",
        "what-if",
        "Unverified",
        "Stop spending",
        "@secure()",
        "existing",
        "module",
        "output",
        "param",
    ]:
        assert needle in text, needle


def test_infra_readme_states_nothing_was_deployed() -> None:
    assert "nothing was deployed" in _text("README.md").lower()


def test_infra_readme_lists_job_commands() -> None:
    text = _text("README.md")
    assert "az containerapp job start" in text
    assert "--name fault" in text
    assert "--name loadgen" in text
    for secret in [
        "openai-api-key",
        "search-api-key",
        "fault-admin-token",
        "postgres-password",
        "orders-database-url",
    ]:
        assert secret in text, secret


def test_top_level_readme_says_nothing_was_deployed() -> None:
    text = (ROOT / "README.md").read_text().lower()
    assert "nothing was deployed" in text
    assert "infra/foundation.bicep" in text


def test_readme_does_not_use_job_start_args_that_the_cli_ignores() -> None:
    text = _text("README.md")
    # The CLI ignores job start --args and --env-vars without --image; --image drops the template.
    assert not re.search(r"job start[^\n]*--(args|env-vars)", text)
    assert "--yaml" in text


def test_internal_apps_allow_http_but_external_does_not() -> None:
    assert "allowInsecure: ingress == 'internal'" in _text("modules/containerapp.bicep")


def test_apps_call_each_other_by_app_name() -> None:
    text = _text("apps.bicep")
    assert ".outputs.fqdn}" not in text.replace("api.outputs.fqdn", "")
    assert "http://${lgtm.outputs.name}:4318" in text
    assert "http://${payments.outputs.name}'" in text


def test_postgres_has_a_tcp_scale_rule() -> None:
    block = _module_block(_text("apps.bicep"), "postgres")
    assert "tcp:" in block


def test_external_ingress_without_ranges_denies_everything() -> None:
    assert "action: 'Deny'" in _text("modules/containerapp.bicep")


def test_api_receives_the_ip_allowlist() -> None:
    assert "allowedIpRanges: allowedIpRanges" in _module_block(_text("apps.bicep"), "api")


def test_readme_secret_loop_prompts_instead_of_repeating_a_placeholder() -> None:
    text = _text("README.md")
    assert '--value "<value>"' not in text
    assert "read -rs" in text


def test_every_dockerfile_runs_as_non_root() -> None:
    dockerfiles = [
        "api/Dockerfile",
        "ingestion/Dockerfile",
        "demo_system/Dockerfile",
        "mcp_servers/runbook_search/Dockerfile",
        "mcp_servers/telemetry/Dockerfile",
    ]
    for path in dockerfiles:
        text = (ROOT / path).read_text()
        assert "useradd" in text and "USER app" in text, path
        assert text.index("useradd") < text.index("USER app"), path


def test_stateful_apps_use_their_own_min_replicas_param() -> None:
    text = _text("apps.bicep")
    assert re.search(r"param stateMinReplicas int = 1\n", text)
    assert "minReplicas: stateMinReplicas" in _module_block(text, "postgres")
    assert "minReplicas: stateMinReplicas" in _module_block(text, "lgtm")
    for symbol in ["payments", "orders", "frontend"]:
        assert "minReplicas: demoMinReplicas" in _module_block(text, symbol)


def test_tcp_ingress_omits_http_only_settings() -> None:
    text = _text("modules/containerapp.bicep")
    match = re.search(r"var tcpIngress = \{.*?^\}$", text, re.S | re.M)
    assert match
    assert "allowInsecure" not in match.group(0)
    assert "ipSecurityRestrictions" not in match.group(0)
    assert "additionalPortMappings" not in match.group(0)
    assert "transport == 'tcp' ? tcpIngress : httpIngress" in text


def test_dockerignore_secret_patterns_are_recursive() -> None:
    lines = set((ROOT / ".dockerignore").read_text().splitlines())
    assert {"**/*.pem", "**/*.key"} <= lines


def test_content_safety_account_is_free_tier_in_sweden_central() -> None:
    text = _text("main.bicep")
    match = re.search(r"^resource contentSafety .*?^}$", text, re.S | re.M)
    assert match
    block = match.group(0)
    assert "kind: 'ContentSafety'" in block
    assert "name: 'F0'" in block
    assert "customSubDomainName" in block
    assert "param contentSafetyLocation string = 'swedencentral'" in text
    assert "output contentSafetyEndpoint" in text


def test_content_safety_is_optional_in_main() -> None:
    text = _text("main.bicep")
    # A parameter file from before this account must still deploy, and must not create it.
    assert "param contentSafetyName string = ''" in text
    assert "= if (!empty(contentSafetyName)) {" in text
    assert "param contentSafetyName = ''" in _text("main.example.bicepparam")


def test_only_the_api_gets_the_content_safety_settings() -> None:
    text = _text("apps.bicep")
    api = _module_block(text, "api")
    assert "CONTENT_SAFETY_ENDPOINT" in text and "CONTENT_SAFETY_API_KEY" in text
    assert "contentSafetyEnv" in api and "contentSafetySecrets" in api
    for symbol in ["mcpRunbookSearch", "mcpTelemetry", "ingestionJob"]:
        block = _module_block(text, symbol)
        assert "CONTENT_SAFETY" not in block and "contentSafety" not in block, symbol


def test_content_safety_is_optional_in_apps() -> None:
    text = _text("apps.bicep")
    # An empty endpoint leaves the secret out, so a vault without it still deploys.
    assert "param contentSafetyEndpoint string = ''" in text
    assert "!empty(contentSafetyEndpoint)" in text
    assert "secretRef: 'content-safety-api-key'" in text
    assert "content-safety-api-key" in _text("README.md")
    # Copying the example must not point the API at a secret that does not exist yet.
    assert "param contentSafetyEndpoint = ''" in _text("apps.example.bicepparam")
