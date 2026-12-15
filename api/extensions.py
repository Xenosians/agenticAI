import secrets

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, ConfigDict

from config import get_settings
from services.extensions.service import ModelConnectionError, command
from services.extensions.probe import ProviderProbeError
from services.extensions.diagnostics import HarnessFailure
from services.extensions.document_ingestion import DocumentIngestionError
from services.extensions.transform import TransformError
from services.knowledge.crawler import CrawlError
from services.extensions.skills import SkillError
from services.extensions.tool_switches import ToolSwitchError
from services.extensions.links import LinkError
from services.lua_adapters.runtime import LuaAdapterError


router = APIRouter()


def require_internal(request: Request):
    expected = get_settings().require_internal_job_token()
    supplied = request.headers.get("x-internal-token", "")
    if not supplied or not secrets.compare_digest(expected, supplied):
        raise HTTPException(401, "Internal authentication required")


def internal_owner(request: Request) -> str:
    """The ``owner`` an internal route names, read only after the internal token: an unauthenticated call is a 401
    whatever its parameters, never a 422 that describes them (as api/automation.py reads its owner)."""
    require_internal(request)
    owner = request.query_params.get("owner", "")
    if not 1 <= len(owner) <= 200:
        raise HTTPException(422, "owner_required")
    return owner


class ExtensionCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(min_length=1, max_length=200)
    action: str = Field(min_length=1, max_length=40)
    payload: dict = Field(default_factory=dict)


@router.post("/internal/v1/extensions")
async def extensions(body: ExtensionCommand, request: Request):
    require_internal(request)
    try:
        return await command(body.owner, body.action, body.payload, get_settings())
    except ProviderProbeError as exc:
        # Only curated probe diagnostics may cross the public boundary.
        # Raw provider response bodies and credentials are never forwarded.
        raise HTTPException(
            422,
            exc.public_detail(),
        ) from None

    except TransformError as exc:
        # A transform's code and a bounded message about the owner's own script.
        raise HTTPException(422, exc.public_detail()) from None

    except CrawlError as exc:
        # A crawl refusal: a stable crawl_* code and a fixed message, never page content.
        raise HTTPException(422, exc.public_detail()) from None

    except SkillError as exc:
        # A skill refusal: a stable skill_* code and a fixed message, never the skill's text.
        raise HTTPException(422, exc.public_detail()) from None

    except ToolSwitchError as exc:
        # A tool switch refusal: a stable tool_* code and a fixed message.
        raise HTTPException(422, exc.public_detail()) from None

    except LinkError as exc:
        # A refused Proxmox or Tailscale link: a stable link_* code; never the secret.
        raise HTTPException(422, exc.public_detail()) from None

    except ModelConnectionError as exc:
        # A refused model connection: a stable model_* code and the field to fix; never the key.
        raise HTTPException(422, exc.public_detail()) from None

    except DocumentIngestionError as exc:
        # Stable parser outcomes; never reveal the uploaded binary or parser internals.
        raise HTTPException(422, exc.public_detail()) from None

    except LuaAdapterError as exc:
        # The Lua stage refused before dispatch: a stable lua_adapter_* code and a
        # generic message, never the script's own error text or the payload.
        raise HTTPException(422, {"code": exc.code, "message": exc.message}) from None

    except HarnessFailure as exc:
        # HarnessFailure contains only server-generated backend/provider
        # identifiers, a bounded category, and optional exit status.
        # Never forward raw stderr or provider response bodies.
        raise HTTPException(
            422,
            {
                "code":
                    exc.category,

                "message":
                    (
                        f"{exc.backend} harness could not "
                        "complete the selected model request."
                    ),
            },
        ) from None

    except (ValueError, KeyError, TypeError):
        # Public responses must never interpolate stored tokens or raw provider bodies.
        raise HTTPException(
            422,
            (
                "Extension request rejected. Check fields, "
                "resource ownership, admission and endpoint access."
            ),
        ) from None
