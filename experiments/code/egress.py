import ssl, socket, urllib.request as u, traceback
socket.setdefaulttimeout(15)
for name,url in (("hf-api","https://huggingface.co/api/models/gpt2"),
                 ("pypi","https://pypi.org/simple/transformers/")):
    for attempt in (1,2,3):
        try:
            r=u.urlopen(url); print(f"{name} try{attempt}: {r.status} len={len(r.read(200))}"); break
        except Exception as e:
            print(f"{name} try{attempt}: {type(e).__name__}: {e}")
try:
    ctx=ssl.create_default_context(); s=ctx.wrap_socket(socket.create_connection(("huggingface.co",443),10), server_hostname="huggingface.co")
    print("TLS handshake OK, peer cert issuer:", dict(x[0] for x in s.getpeercert()["issuer"]))
except Exception as e:
    print("TLS handshake FAIL:", type(e).__name__, e)
