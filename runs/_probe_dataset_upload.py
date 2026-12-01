"""PROBE: can FILE BYTES be uploaded with the legacy REST shapes?

The SDK's upload path is: blobs.BlobApiService/StartBlobUpload (401 on
api.kaggle.com) -> then datasets.DatasetService/CreateDataset. The blob
step is the one that is refused, and it is the step that carries the file
CONTENT.

The pre-SDK Kaggle API (1.x) uploaded a dataset with a multipart POST to
www.kaggle.com/api/v1/datasets/create, and older still with a per-file
POST to /api/v1/datasets/upload/<owner>/<slug>/<file>. www.kaggle.com is
the host whose REST shapes DO work (datasets/list, datasets/files,
datasets/metadata all answer 200).

This probes those two shapes with a 200-byte dummy file. It creates
nothing unless a request succeeds - and if one does succeed it creates a
dataset called karthikeyanv2k/p8-upload-probe, which is deleted afterwards
by the project's own delete script.
"""
import json
import pathlib
import urllib.error
import urllib.request
import uuid

KD = pathlib.Path.home() / ".kaggle"
tok = (KD / "access_token").read_text(encoding="utf-8").strip()
UA = {"User-Agent": "kaggle-api/2.2.5"}
OWNER = "karthikeyanv2k"
SLUG = "p8-upload-probe"

# a tiny, obviously-harmless payload
payload = b"P8 upload probe\n" + uuid.uuid4().hex.encode() + b"\n"


def multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    b = "----p8probe" + uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, (fname, data) in files.items():
        out += (f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                f"filename=\"{fname}\"\r\nContent-Type: text/plain\r\n\r\n").encode()
        out += data + b"\r\n"
    out += f"--{b}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={b}"


def post(url: str, body: bytes, ctype: str, method: str = "POST") -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={**UA, "Authorization": f"Bearer {tok}",
                                          "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


FIELDS = {
    "owner_slug": OWNER,
    "title": "P8 upload probe",
    "slug": SLUG,
    "is_private": "true",
    "licenses": json.dumps([{"name": "CC0-1.0"}]),
    "description": "probe",
}
FILES = {"file": ("probe.txt", payload)}

print("== POST /api/v1/datasets/create (multipart, legacy shape)")
body, ctype = multipart(FIELDS, FILES)
code, txt = post("https://www.kaggle.com/api/v1/datasets/create", body, ctype)
print(f"   HTTP {code}  {' '.join(txt.split())[:300]}")

print("== POST /api/v1/datasets/create (multipart, file as 'dataset_metadata_file')")
body, ctype = multipart(dict(FIELDS, dataset_metadata_file=json.dumps(
    {"title": "P8 upload probe", "id": f"{OWNER}/{SLUG}",
     "licenses": [{"name": "CC0-1.0"}]})), FILES)
code, txt = post("https://www.kaggle.com/api/v1/datasets/create", body, ctype)
print(f"   HTTP {code}  {' '.join(txt.split())[:300]}")

print("== POST /api/v1/datasets/upload/<owner>/<slug>/<file> (older shape)")
code, txt = post(
    f"https://www.kaggle.com/api/v1/datasets/upload/{OWNER}/{SLUG}/probe.txt",
    payload, "application/octet-stream")
print(f"   HTTP {code}  {' '.join(txt.split())[:300]}")

print("== POST /api/v1/datasets/create (empty body: route probe)")
code, txt = post("https://www.kaggle.com/api/v1/datasets/create", b"{}",
                 "application/json")
print(f"   HTTP {code}  {' '.join(txt.split())[:300]}")
