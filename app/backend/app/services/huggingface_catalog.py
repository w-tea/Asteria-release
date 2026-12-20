"""File-level catalogue for Hugging Face model repositories. We never run repository code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from urllib.parse import parse_qs, quote, unquote, urlsplit
from urllib.request import Request

import httpx

from app.core.config import AppConfig
from app.services.civitai_types import CATEGORIES, DIRECTORIES
from app.services.managed_artifacts import ManagedArtifactSpec, _strict_https_open
from app.services.model_library import MODEL_TYPE_EXTENSIONS
from app.services.windows_secrets import WindowsSecretStore, _dpapi_protect, _dpapi_unprotect

HOST = "https://huggingface.co"
IDENT = re.compile(r"[\w.-]+(?:/[\w.-]+)?", re.ASCII)
EXTENSIONS = frozenset.union(*[MODEL_TYPE_EXTENSIONS[c] for c in CATEGORIES.values()])
COMPONENTS = {"unet", "text_encoder", "text_encoder_2", "text_encoder_3", "text_encoders", "tokenizer", "transformer", "scheduler", "safety_checker"}


def key_path():
    return AppConfig().secret_dir / "huggingface-token.dpapi"


def store_token(token):
    token = token.strip()
    if not token or not token.isascii() or not token.isprintable():
        raise ValueError("invalid_key")
    WindowsSecretStore._write_atomic(key_path(), _dpapi_protect(token.encode("ascii")))


def headers():
    key = key_path()
    return {"Authorization": "Bearer "+_dpapi_unprotect(key.read_bytes()).decode("ascii")} if key.is_file() else {}


def safe_path(path):
    parts = path.split("/")
    return bool(path) and all(p and p not in {".",".."} and not p.endswith((" ",".")) and
        not PureWindowsPath(p).is_reserved() and not re.search(r'[<>:"\\|?*\x00-\x1f]',p) for p in parts)


def repo_id(value):
    if not IDENT.fullmatch(value) or not safe_path(value):
        raise ValueError("invalid_repository")
    return value


def model_target(q):
    if "://" not in q:
        return (repo_id(q),"main",None) if "/" in q else None
    url=urlsplit(q)
    if url.scheme!="https" or url.netloc.lower()!="huggingface.co":
        raise ValueError("invalid_model_url")
    parts=url.path.strip("/").split("/")
    at=next((i for i in (1,2) if i<len(parts) and parts[i] in {"blob","resolve","tree"}),len(parts))
    repo=repo_id("/".join(parts[:at]))
    if at==len(parts):
        return repo,"main",None
    if at+1>=len(parts):
        raise ValueError("missing_revision")
    rev=unquote(parts[at+1])
    name=unquote("/".join(parts[at+2:]))
    if not safe_path(rev) or (name and not safe_path(name)) or (not name and parts[at]!="tree"):
        raise ValueError("invalid_model_url")
    return repo,rev,(name+"/" if name and parts[at]=="tree" else name or None)


def info(repo, revision):
    path="/api/models/"+repo_id(repo)+"/revision/"+quote(revision,safe="")
    response=httpx.get(HOST+path,params={"blobs":"true"},headers=headers(),timeout=16,follow_redirects=True)
    response.raise_for_status()
    return response.json()


def hinted_kind(path, tags):
    text=path.casefold()
    parts=PurePosixPath(text).parts
    if "diffusion_models" in parts or "checkpoints" in parts: return "Checkpoint"
    if "vae" in parts or PurePosixPath(text).stem.startswith(("vae","sdxl_vae","sd-vae","sdxl-vae")): return "VAE"
    cues=(("Controlnet","controlnet"),("LORA","lora"),("TextualInversion","embedding"),
          ("Detection","adetailer"),("Upscaler","upscal"),("Upscaler","esrgan"))
    for k,s in cues:
        if s in text: return k
    tagset={str(t).casefold() for t in tags}
    for k,s in (*cues,("VAE","vae"),("TextualInversion","textual-inversion")):
        if s in tagset: return k
    return None


def model_card(data,selected):
    repo=repo_id(data["id"])
    rev=data["sha"]
    if not re.fullmatch("[0-9a-f]{40}",rev): raise ValueError("invalid_revision")
    files=[]
    thumbnail=None
    for entry in data.get("siblings",[]):
        name=entry["rfilename"]
        if not safe_path(name): continue
        path=PurePosixPath(name)
        if path.name.casefold() in {"cover.png","cover.jpg","thumbnail.png","thumbnail.jpg","preview.png"} and not thumbnail:
            thumbnail=HOST+"/"+repo+"/resolve/"+rev+"/"+quote(name)
        if path.suffix.lower() not in EXTENSIONS or any(p.lower() in COMPONENTS for p in path.parts[:-1]): continue
        if re.search(r"-\d{5}-of-\d{5}\.",name) or path.name in {"training_args.bin","optimizer.pt","scheduler.pt","rng_state.pth"}: continue
        sha=(entry.get("lfs") or {}).get("sha256") or ""
        files.append({"name":name,"sha256":sha.lower() if re.fullmatch("[a-fA-F0-9]{64}",sha) else None,
                      "bytes":entry.get("size"),"kind":hinted_kind(name,data.get("tags",[]))})
    if selected and selected.endswith("/"):
        files=[f for f in files if f["name"].startswith(selected)]
        selected=None
    if selected and not any(f["name"]==selected for f in files): raise ValueError("not_a_standalone_file")
    return {"id":repo,"name":repo,"site":"hf","revision":rev,"selected_file":selected,
            "thumbnail":thumbnail,"versions":[{"id":1,"name":rev[:12],"files":files}]}


def search(query, field, cursor):
    target=model_target(query.strip())
    if target:
        repo,rev,name=target
        return {"items":[model_card(info(repo,rev),name)],"next_cursor":None}
    params={"limit":8,"sort":"downloads"}
    if query: params["filter" if field=="tag" else "search"]=query
    else: params["pipeline_tag"]="text-to-image"
    if cursor: params["cursor"]=cursor
    response=httpx.get(HOST+"/api/models",params=params,headers=headers(),timeout=15)
    response.raise_for_status()
    def card(row):
        return model_card(info(row["id"],"main"),None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        cards=list(pool.map(card,response.json()))
    next_url=response.links.get("next",{}).get("url","")
    return {"items":[c for c in cards if c["versions"][0]["files"]],
            "next_cursor":parse_qs(urlsplit(next_url).query).get("cursor",[None])[0]}


def download_spec(root,kind,repo,rev,name,digest,*,get_info=info):
    repo_id(repo)
    if not re.fullmatch("[0-9a-f]{40}",rev) or not safe_path(name): raise ValueError("invalid_download")
    card=model_card(get_info(repo,rev),name)
    f=next((f for f in card["versions"][0]["files"] if f["name"]==name and f["sha256"]==digest),None)
    if (not f or card["revision"]!=rev or card["id"]!=repo or not f["bytes"] or
            Path(name).suffix.lower() not in MODEL_TYPE_EXTENSIONS[CATEGORIES[kind]]):
        raise ValueError("model_file_changed")
    dest=root/DIRECTORIES[kind]/repo/name
    if dest.exists(): raise FileExistsError(dest.name)
    return ManagedArtifactSpec(1,"hf-"+digest,HOST+"/"+repo+"/resolve/"+rev+"/"+quote(name),
                               dest,f["bytes"],digest,"file",require_https=True,create_only=True)


def open_model_file(request: Request, *, timeout):
    url=urlsplit(request.full_url)
    if url.scheme!="https" or url.netloc!="huggingface.co": raise ValueError("unexpected_download_host")
    for k,v in headers().items(): request.add_unredirected_header(k,v)
    return _strict_https_open(request,timeout=timeout)
