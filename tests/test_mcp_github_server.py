"""
Unit tests for mcp_github_server's error-message logic -- no network calls,
no real GitHub API access. See mcp_github_server._github_error_message's
own docstring for the regression this covers: the old handler blamed a
"missing" GITHUB_TOKEN on every 401/403 regardless of whether one was
actually configured.
"""
import io
import json
import urllib.error

import mcp_github_server as ghs


def _http_error(code: int, message: str, reason: str = "") -> urllib.error.HTTPError:
    body = json.dumps({"message": message}).encode("utf-8")
    return urllib.error.HTTPError(
        url="https://api.github.com/search/repositories", code=code,
        msg=reason or message, hdrs=None, fp=io.BytesIO(body))


class TestGithubErrorMessage:
    def test_401_with_no_token_configured_blames_missing_token(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "")
        result = ghs._github_error_message(_http_error(401, "Bad credentials"))
        assert "no GITHUB_TOKEN is configured" in result
        assert "Bad credentials" in result

    def test_401_with_a_token_configured_says_it_was_rejected_not_missing(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "gho_realtoken")
        result = ghs._github_error_message(_http_error(401, "Bad credentials"))
        assert "no GITHUB_TOKEN is configured" not in result
        assert "rejected" in result
        assert "Bad credentials" in result

    def test_403_rate_limit_with_a_token_configured_does_not_blame_missing_token(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "gho_realtoken")
        result = ghs._github_error_message(
            _http_error(403, "API rate limit exceeded for 1.2.3.4."))
        assert "no GITHUB_TOKEN is configured" not in result
        assert "rate limit" in result
        assert "configured" in result

    def test_403_with_no_token_configured_still_suggests_setting_one(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "")
        result = ghs._github_error_message(
            _http_error(403, "API rate limit exceeded for 1.2.3.4."))
        assert "no GITHUB_TOKEN is configured" in result

    def test_other_status_codes_pass_through_the_github_message(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "gho_realtoken")
        result = ghs._github_error_message(_http_error(422, "Validation Failed"))
        assert "422" in result
        assert "Validation Failed" in result

    def test_unparseable_body_does_not_crash(self, monkeypatch):
        monkeypatch.setattr(ghs, "GITHUB_TOKEN", "gho_realtoken")
        err = urllib.error.HTTPError(
            url="https://api.github.com/search/repositories", code=500,
            msg="Internal Server Error", hdrs=None, fp=io.BytesIO(b"not json"))
        result = ghs._github_error_message(err)
        assert "500" in result
