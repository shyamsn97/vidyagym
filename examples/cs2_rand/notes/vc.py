import socket,struct,time,sys
def pkt(cmd):
    p=cmd.encode()+b"\0"
    return b"CMND"+struct.pack(">IHH",0x00D40000,12+len(p),0)+p
def recv_all(s,t=1.0):
    s.settimeout(t);buf=b""
    try:
        while True:
            d=s.recv(1<<20)
            if not d:break
            buf+=d
            s.settimeout(0.4)
    except Exception:pass
    return buf
def parse(buf):
    i=0;out=[]
    while i+12<=len(buf):
        t=buf[i:i+4];ln=struct.unpack(">H",buf[i+8:i+10])[0]
        if ln<12:break
        body=buf[i+12:i+ln]
        if t==b"PRNT": out.append(body[24:].split(b"\0")[0].decode(errors="replace"))
        i+=ln
    return out
if __name__=="__main__":
    s=socket.create_connection(("127.0.0.1",2121),timeout=5)
    recv_all(s,0.5)
    for c in sys.argv[1:]:
        s.sendall(pkt(c));print(">>",c)
        for l in parse(recv_all(s)):
            if "SteamNetworkingSockets" in l or "usually a symptom" in l: continue
            print(l.rstrip())
