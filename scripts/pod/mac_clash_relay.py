"""Reverse TCP relay: reach the Mac's local proxy from inside the pod over kubectl exec.

The pod side listens on 127.0.0.1:<POD_PORT>; the Mac bridge connects each
channel to 127.0.0.1:<MAC_PORT> (a local clash instance). Start this script
on the Mac first, then set http_proxy/https_proxy to
http://127.0.0.1:<POD_PORT> inside the pod.

Usage: MAC_PROXY_PORT=65489 python scripts/pod/mac_clash_relay.py
"""

import base64
import json
import os
import socket
import subprocess
import sys
import threading

POD_PORT = int(os.environ.get("POD_PORT", "18890"))
MAC_PORT = int(os.environ.get("MAC_PROXY_PORT", "7897"))
POD_NAME = os.environ.get("POD_NAME", "zhangxizhe-diffsynth-dc2d-worker-0")

remote = r'''
import socket,threading,sys,json,base64,os,traceback
lock=threading.Lock(); channels={}; count=0

def emit(msg):
 with lock: sys.stdout.write(json.dumps(msg)+'\n'); sys.stdout.flush()
def reader():
 for line in sys.stdin:
  try:
   m=json.loads(line); s=channels.get(m['id'])
   if s is None: continue
   if m['type']=='data': s.sendall(base64.b64decode(m['data']))
   elif m['type']=='close':
    try: s.shutdown(socket.SHUT_WR)
    except OSError: pass
  except Exception:
   traceback.print_exc(file=sys.stderr); sys.stderr.flush()
 print('RELAY_STDIN_EOF',file=sys.stderr,flush=True)
 os._exit(0)
def pump(s,i):
 emit({'id':i,'type':'open'})
 try:
  while True:
   data=s.recv(65536)
   if not data:break
   emit({'id':i,'type':'data','data':base64.b64encode(data).decode()})
 except OSError:pass
 emit({'id':i,'type':'close'})
def serve():
 global count
 while True:
  s,a=server.accept();count+=1;channels[count]=s
  print('RELAY_ACCEPT %d'%count,file=sys.stderr,flush=True)
  threading.Thread(target=pump,args=(s,count),daemon=True).start()
threading.Thread(target=reader,daemon=True).start()
server=socket.socket(); server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('127.0.0.1',__PORT__));server.listen(16)
print('POD_RELAY_READY 127.0.0.1:__PORT__',file=sys.stderr,flush=True)
serve()
'''.replace("__PORT__", str(POD_PORT))

p = subprocess.Popen(
    ["kubectl", "--context", "icce-大模型-internal", "-n", "world-model",
     "exec", "-i", POD_NAME,
     "--", "python3", "-u", "-c", remote],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
)

lock = threading.Lock()
channels = {}


def emit(m):
    with lock:
        p.stdin.write(json.dumps(m) + "\n")
        p.stdin.flush()


def pump(s, i):
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            emit({"id": i, "type": "data", "data": base64.b64encode(d).decode()})
    except OSError:
        pass
    emit({"id": i, "type": "close"})


print(f"MAC_BRIDGE pid={os.getpid()} pod={POD_NAME} -> clash 127.0.0.1:{MAC_PORT}, pod port {POD_PORT}", flush=True)
for line in p.stdout:
    m = json.loads(line)
    i = m["id"]
    try:
        if m["type"] == "open":
            s = socket.create_connection(("127.0.0.1", MAC_PORT), timeout=20)
            s.settimeout(None)
            channels[i] = s
            threading.Thread(target=pump, args=(s, i), daemon=True).start()
        elif m["type"] == "data":
            channels[i].sendall(base64.b64decode(m["data"]))
        elif i in channels:
            channels[i].shutdown(socket.SHUT_WR)
    except OSError:
        emit({"id": i, "type": "close"})
sys.exit(p.wait())
