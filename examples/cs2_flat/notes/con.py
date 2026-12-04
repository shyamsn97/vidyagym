import socket,sys,time
s=socket.create_connection(("127.0.0.1",2121),timeout=3)
def rd(t=1.5):
    s.settimeout(0.3); out=b""; e=time.time()+t
    while time.time()<e:
        try:
            d=s.recv(65536)
            if not d: break
            out+=d
        except Exception: pass
    return out.decode(errors="replace")
print(rd(0.8))
for c in sys.argv[1:]:
    s.sendall((c+"\n").encode()); print(">>",c); print(rd(float(3)))
