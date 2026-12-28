import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from demo_system.common.faults import (
    AdminTokenMissing,
    FaultSwitch,
    UnknownFault,
    build_admin_router,
    read_admin_token,
)

TOKEN = "t-123"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_client(allowed=("slow_handler", "slow_query")) -> tuple[TestClient, FaultSwitch]:
    switch = FaultSwitch(frozenset(allowed))
    app = FastAPI()
    app.include_router(build_admin_router(switch, TOKEN))
    return TestClient(app), switch


def test_switch_starts_with_no_fault():
    assert FaultSwitch(frozenset({"a"})).active is None


def test_switch_sets_and_clears():
    switch = FaultSwitch(frozenset({"a"}))
    switch.set("a")
    assert switch.active == "a"
    switch.set(None)
    assert switch.active is None


def test_switch_rejects_a_fault_the_service_does_not_own():
    switch = FaultSwitch(frozenset({"a"}))
    with pytest.raises(UnknownFault):
        switch.set("b")
    assert switch.active is None


def test_is_active_matches_only_the_named_fault():
    switch = FaultSwitch(frozenset({"a", "b"}))
    switch.set("a")
    assert switch.is_active("a") and not switch.is_active("b")


BAD_AUTH = [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}]


@pytest.mark.parametrize("headers", BAD_AUTH)
def test_post_without_the_right_token_is_401_and_changes_nothing(headers):
    client, switch = make_client()
    response = client.post("/admin/fault", json={"name": "slow_handler"}, headers=headers)
    assert response.status_code == 401
    assert switch.active is None


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_get_without_the_right_token_is_401(headers):
    client, _ = make_client()
    assert client.get("/admin/fault", headers=headers).status_code == 401


def test_post_sets_a_fault_and_get_reports_it():
    client, switch = make_client()
    response = client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"name": "slow_query"}
    assert switch.active == "slow_query"
    assert client.get("/admin/fault", headers=AUTH).json() == {"name": "slow_query"}


def test_post_null_clears_the_fault():
    client, switch = make_client()
    client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH)
    response = client.post("/admin/fault", json={"name": None}, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"name": None}
    assert switch.active is None


def test_unknown_fault_name_is_422_and_keeps_the_current_fault():
    client, switch = make_client()
    client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH)
    response = client.post("/admin/fault", json={"name": "nope"}, headers=AUTH)
    assert response.status_code == 422
    assert switch.active == "slow_query"


def test_a_missing_name_field_is_422():
    client, _ = make_client()
    assert client.post("/admin/fault", json={}, headers=AUTH).status_code == 422


def test_read_admin_token_returns_the_value():
    assert read_admin_token({"FAULT_ADMIN_TOKEN": " abc "}) == "abc"


@pytest.mark.parametrize("env", [{}, {"FAULT_ADMIN_TOKEN": ""}, {"FAULT_ADMIN_TOKEN": "  "}])
def test_read_admin_token_refuses_to_start_without_a_token(env):
    with pytest.raises(AdminTokenMissing):
        read_admin_token(env)


def test_router_refuses_an_empty_token():
    with pytest.raises(AdminTokenMissing):
        build_admin_router(FaultSwitch(frozenset({"a"})), "")
