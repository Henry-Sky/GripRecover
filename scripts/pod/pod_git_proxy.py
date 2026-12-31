"""TCP tunnel from the Mac into the training pod over kubectl exec.

Forwards Mac-side connections on 127.0.0.1:8888 to 127.0.0.1:18888 inside
the pod container, multiplexed as JSON/base64 messages over the exec's
stdin/stdout. Historical helper from the tmp-pod era; kept for reference
when a replacement pod has the same network restrictions.
"""

import base64
import json
import os
import socket
import subprocess
import sys
import threading

remote = r'''
import socket,threading,sys,json,base64,os
lock=threading.Lock(); channels={}; count=0

def emit(msg):
 with lock: sys.stdout.write(json.dumps(msg)+'\n'); sys.stdout.flush()
def reader():
 for line in sys.stdin:
  m=json.loads(line); s=channels.get(m['id'])
  if s is None: continue
  try:
   if m['type']=='data': s.sendall(base64.b64decode(m['data']))
   else: s.shutdown(socket.SHUT_WR)
  except OSError: pass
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
threading.Thread(target=reader,daemon=True).start()
server=socket.socket(); server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('127.0.0.1',18888));server.listen(16)
print('POD_PROXY_READY 127.0.0.1:18888',file=sys.stderr,flush=True)
while True:
 s,a=server.accept();count+=1;channels[count]=s;threading.Thread(target=pump,args=(s,count),daemon=True).start()
'''

p = subprocess.Popen(
    ["kubectl", "--context", "icce-大模型-internal", "-n", "world-model",
     "exec", "-i", "henry-workstation-tmp-worker-0", "-c", "pytorch",
     "--", "python", "-u", "-c", remote],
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


print("MAC_BRIDGE_PID", os.getpid(), flush=True)
for line in p.stdout:
    m = json.loads(line)
    i = m["id"]
    try:
        if m["type"] == "open":
            s = socket.create_connection(("127.0.0.1", 8888), timeout=20)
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
