"""Compat-matrix cases. Each case is run as `/bin/sh -c CMD` inside an overlay of the image rootfs.

Fields: id, image (rootfs name from images.lock), cmd, area (grouping), timeout (s, default 90),
user (default root), net (True = host network namespace; default isolated with only `lo`).
Commands must be deterministic: print only values that do not vary between runs.
"""
CASES = []
def case(id, image, cmd, area, timeout=120, user="root", net=False):
    CASES.append(dict(id=id, image=image, cmd=cmd.strip("\n"), area=area, timeout=timeout, user=user, net=net))

# ----------------------------------------------------------------------------- shells, coreutils
D = "debian"
case("sh-echo", D, "echo hello; uname -m; id -u", "shell")
case("bash-features", D, r'''
bash -c 'a=(3 1 2); f(){ echo "f:$1"; }; f x; for i in "${a[@]}"; do echo $i; done | sort -n | tr "\n" " "; echo
declare -A m=([a]=1 [b]=2); echo ${m[b]}; x=$(echo sub | tr a-z A-Z); echo $x
cat <(echo procsub); echo $((2**40)); printf "%05.1f|%s\n" 3.14159 ok
trap "echo trapped" EXIT; ( exit 3 ); echo rc=$?'
''', "shell")
case("bash-fork-exec", D, "for i in $(seq 1 60); do /bin/true; /bin/echo -n .; done; echo; bash -c 'for i in 1 2 3; do (echo sub$i) & done; wait' | sort", "shell")
case("coreutils-basic", D, r'''
seq 1 2000 | sort -rn | head -3; seq 1 100 | paste -sd+ | bc 2>/dev/null || echo nobc
printf 'b\na\nc\n' | sort | uniq -c | tr -s ' '; echo abc | tr a-c A-C; echo "a,b,c" | cut -d, -f2
date -u -d @86400 +%F; expr 7 \* 6; basename /a/b/c.txt .txt; dirname /a/b/c; readlink -f /usr/bin/../bin/sh
printf 'x%.0s' $(seq 1 100) | wc -c; touch /tmp/f; stat -c '%s %F' /tmp/f; mktemp -d >/dev/null && echo mk
''', "shell")
case("coreutils-hash-dd", D, "dd if=/dev/zero bs=1M count=64 2>/dev/null | sha256sum; seq 1 100000 | md5sum; seq 1 100000 | sha1sum; seq 1 50000 | sha512sum | cut -c1-32", "shell")
case("sed-awk-grep", D, r'''
seq 1 200 > /tmp/n; sed -n '10,12p;$p' /tmp/n; sed 's/1/X/g' /tmp/n | grep -c X; awk '{s+=$1} END{print s, NR}' /tmp/n
awk 'BEGIN{printf "%.3f\n", atan2(0,-1)}'; grep -E '^1[0-9]$' /tmp/n | tr '\n' ' '; echo; grep -c 9 /tmp/n; sed -E 's/([0-9])([0-9])/\2\1/' /tmp/n | head -3
''', "shell")
case("find-tar-gzip", D, r'''
mkdir -p /tmp/t/a/b /tmp/t/c; for i in 1 2 3 4 5; do seq 1 $((i*300)) > /tmp/t/a/b/f$i; done; ln -s a /tmp/t/lnk; chmod 600 /tmp/t/a/b/f2
find /tmp/t | sort; find /tmp/t -type f -size +1k | wc -l; tar -C /tmp -czf /tmp/t.tgz t; tar -tzf /tmp/t.tgz | sort | head -4
mkdir /tmp/x; tar -C /tmp/x -xzf /tmp/t.tgz; diff -r /tmp/t /tmp/x/t && echo same; gzip -9 -c /tmp/t/a/b/f5 | gzip -dc | cmp - /tmp/t/a/b/f5 && echo gz-ok
ls -l /tmp/x/t/a/b | awk '{print $1, $5, $9}'; find /tmp/t -name 'f*' -print0 | xargs -0 -n2 echo | wc -l
''', "shell")
case("perl-basic", D, r'''
perl -e 'my %h=(a=>1,b=>2); print join(",", map {"$_=$h{$_}"} sort keys %h), "\n"; printf "%.4f\n", 4*atan2(1,1);
$_="Hello World"; s/(\w+)/<$1>/g; print "$_\n"; my @a = sort { $b <=> $a } (5,3,9); print "@a\n"; print "ok\n" if "abc" =~ /^a.c$/;
my $pid = fork(); if (!$pid) { exit 7 } waitpid($pid,0); print $? >> 8, "\n"; pipe(R,W); if(!fork){print W "piped\n";exit} print scalar <R>; wait;'
''', "perl")
case("dpkg-apt-list", D, "dpkg -l | awk 'NR>5{c++} END{print (c>50)}'; dpkg -s bash | grep -E '^(Package|Status|Architecture)'; apt-get --version | head -1; apt-cache stats 2>&1 | head -2; dpkg --print-architecture", "pkg")
case("apt-get-update", D, "apt-get update >/tmp/u.log 2>&1; echo update=$?; apt-cache policy curl | grep -c Candidate; apt-get install -y --no-install-recommends file >/tmp/i.log 2>&1; echo install=$?; file /bin/sh | cut -c1-30", "pkg", timeout=400, net=True)

# ----------------------------------------------------------------------------- python
P = "python"
case("py-version", P, "python3 -V; python3 -c 'import sys, platform; print(sys.version_info[:2], platform.machine(), sys.byteorder)'", "python")
case("py-stdlib-mods", P, r'''
python3 -c "
import json, re, sqlite3, ssl, hashlib, zlib, ctypes, decimal, datetime, struct, bz2, lzma, uuid, socket, select, array, math, itertools
print(json.dumps({'a':[1,2,{'b':None}]}, sort_keys=True)); print(re.findall(r'\d+', 'a1b22c333'))
c=sqlite3.connect(':memory:'); c.execute('create table t(x)'); c.executemany('insert into t values(?)', [(i,) for i in range(100)]); print(c.execute('select sum(x), sqlite_version()>\"3\" from t').fetchone())
print(ssl.OPENSSL_VERSION_NUMBER>0, hashlib.sha256(b'x').hexdigest()[:16], zlib.crc32(b'abc'), decimal.Decimal(1)/decimal.Decimal(7))
print(bz2.decompress(bz2.compress(b'q'*1000))==b'q'*1000, lzma.decompress(lzma.compress(b'z'*1000))==b'z'*1000, struct.pack('<I',1).hex(), math.fsum([0.1]*10))
print(ctypes.CDLL(None).strlen(b'hello'), ctypes.sizeof(ctypes.c_long))
"
''', "python")
case("py-threads-asyncio", P, r'''
python3 -c "
import threading, queue, asyncio, concurrent.futures as cf, time
q=queue.Queue(); r=[]
def w(n):
    for i in range(200): r.append(n)
ts=[threading.Thread(target=w,args=(k,)) for k in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]; print(len(r))
with cf.ThreadPoolExecutor(4) as ex: print(sum(ex.map(lambda x:x*x, range(100))))
async def f(i): await asyncio.sleep(0.01); return i
async def main(): return sum(await asyncio.gather(*[f(i) for i in range(20)]))
print(asyncio.run(main()))
lock=threading.Lock(); cnt=[0]
def inc():
    for _ in range(1000):
        with lock: cnt[0]+=1
ts=[threading.Thread(target=inc) for _ in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]; print(cnt[0])
"
''', "python")
case("py-multiprocessing", P, r'''
python3 -c "
import multiprocessing as mp, os
def sq(x): return x*x
if __name__=='__main__':
    with mp.get_context('fork').Pool(2) as p: print(sum(p.map(sq, range(50))))
    r,w=os.pipe(); pid=os.fork()
    if pid==0: os.write(w,b'child'); os._exit(5)
    print(os.read(r,10), os.waitpid(pid,0)[1]>>8)
    import subprocess; print(subprocess.run(['echo','sub'],capture_output=True,text=True).stdout.strip())
"
''', "python")
case("py-compute", P, r'''
python3 -c "
import time
def fib(n): return n if n<2 else fib(n-1)+fib(n-2)
print(fib(22))
from decimal import Decimal, getcontext; getcontext().prec=60
print(sum(Decimal(1)/Decimal(i*i) for i in range(1,2000))>1)
print(sorted(set(str(2**i)[:3] for i in range(300)))[:5], len(bytes(range(256))*1000))
"
''', "python")
case("py-venv", P, r'''
python3 -m venv /tmp/v 2>&1 | tail -3; /tmp/v/bin/python -c "import sys; print(sys.prefix, sys.base_prefix!=sys.prefix)"; /tmp/v/bin/pip --version | cut -d' ' -f1,2
''', "python", timeout=240)
case("py-pip-local-wheel", P, r'''
cd /tmp && python3 - <<'EOF'
import zipfile
n='demo_pkg-1.0-py3-none-any'
with zipfile.ZipFile('/tmp/'+n+'.whl','w') as z:
    z.writestr('demo_pkg/__init__.py','VALUE=42\n')
    z.writestr('demo_pkg-1.0.dist-info/METADATA','Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.0\n')
    z.writestr('demo_pkg-1.0.dist-info/WHEEL','Wheel-Version: 1.0\nGenerator: x\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
    z.writestr('demo_pkg-1.0.dist-info/RECORD','')
EOF
python3 -m venv --system-site-packages /tmp/v >/dev/null 2>&1; /tmp/v/bin/pip install --no-index --no-deps --disable-pip-version-check -q /tmp/demo_pkg-1.0-py3-none-any.whl 2>&1 | tail -2; /tmp/v/bin/python -c "import demo_pkg; print(demo_pkg.VALUE)"; /tmp/v/bin/pip list --disable-pip-version-check 2>/dev/null | grep demo
''', "python", timeout=300)
case("py-http-local", P, r'''
cd /tmp && echo hi > index.txt && (python3 -m http.server 8801 --bind 127.0.0.1 >/dev/null 2>&1 &) ; sleep 2
python3 -c "
import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8801/index.txt').read())"
''', "python")
case("py-https-net", P, "python3 -c \"import urllib.request; r=urllib.request.urlopen('https://example.com', timeout=30); print(r.status)\"", "network", net=True, timeout=180)

# ----------------------------------------------------------------------------- toolchains (golang image = buildpack-deps: gcc g++ make git perl curl wget openssl)
G = "golang"
case("gcc-hello", G, r'''
cat > /tmp/h.c <<'EOF'
#include <stdio.h>
#include <math.h>
int main(){ printf("hello %.3f\n", sqrt(2.0)); return 3; }
EOF
gcc -O1 -o /tmp/h /tmp/h.c -lm && /tmp/h; echo rc=$?; gcc --version | head -1 | cut -d' ' -f1
''', "gcc", timeout=240)
case("g++-hello-stl", G, r'''
cat > /tmp/h.cc <<'EOF'
#include <iostream>
#include <map>
#include <string>
#include <algorithm>
#include <vector>
int main(){ std::map<std::string,int> m{{"b",2},{"a",1}}; std::vector<int> v{3,1,2}; std::sort(v.begin(),v.end());
 for(auto&[k,x]:m) std::cout<<k<<x<<' '; for(int i:v) std::cout<<i; std::cout<<std::endl; try{ throw std::runtime_error("boom"); }catch(std::exception&e){ std::cout<<e.what()<<"\n"; } }
EOF
g++ -std=c++17 -O1 -o /tmp/hh /tmp/h.cc && /tmp/hh
''', "gcc", timeout=300)
case("make-j2-multifile", G, r'''
mkdir -p /tmp/p && cd /tmp/p
for i in 1 2 3 4 5 6; do printf 'int f%d(int x){ int s=0; for(int i=0;i<x;i++) s+=i*%d; return s; }\n' $i $i > m$i.c; done
{ echo '#include <stdio.h>'; for i in 1 2 3 4 5 6; do echo "int f$i(int);"; done; echo 'int main(){ long t=0;'; for i in 1 2 3 4 5 6; do echo "t+=f$i(100);"; done; echo 'printf("%ld",t); puts(""); return 0; }'; } > main.c
cat > Makefile <<'EOF'
OBJS=main.o m1.o m2.o m3.o m4.o m5.o m6.o
app: $(OBJS)
	gcc -o $@ $(OBJS)
%.o: %.c
	gcc -O1 -c $< -o $@
EOF
make -j2 2>&1 | grep -c 'gcc -O1'; ./app
''', "gcc", timeout=420)
case("gcc-O2-larger", G, r'''
cd /tmp && awk 'BEGIN{print "#include <stdio.h>"; for(i=0;i<200;i++) printf "static int g%d(int x){ int s=0; for(int j=0;j<x;j++) s+=(j^%d)*3; return s; }\n", i, i; print "int main(){ long t=0;"; for(i=0;i<200;i++) printf "t+=g%d(50);\n", i; print "printf(\"%ld\\n\",t); return 0; }"}' > big.c
gcc -O2 -o big big.c && ./big
''', "gcc", timeout=420)
case("git-local", G, r'''
export GIT_AUTHOR_NAME=T GIT_AUTHOR_EMAIL=t@x GIT_COMMITTER_NAME=T GIT_COMMITTER_EMAIL=t@x GIT_AUTHOR_DATE='2020-01-01T00:00:00Z' GIT_COMMITTER_DATE='2020-01-01T00:00:00Z'
git --version | cut -d' ' -f1-2; mkdir /tmp/r && cd /tmp/r && git init -q -b main . && seq 1 500 > a.txt && git add a.txt && git commit -q -m one && echo more >> a.txt && git commit -q -am two
git log --format='%h %s'; git diff HEAD~1 --stat | tail -1; git clone -q /tmp/r /tmp/c && cd /tmp/c && git log --oneline | wc -l && git rev-parse HEAD
cd /tmp/r && git gc -q && git fsck 2>&1 | tail -1; git branch x && git checkout -q x && git status -sb | head -1
''', "git", timeout=240)
case("curl-wget-local", G, r'''
mkdir -p /tmp/www && echo served > /tmp/www/i.txt && cd /tmp/www && (python3 -m http.server 8802 --bind 127.0.0.1 >/dev/null 2>&1 &) ; sleep 2
curl -s http://127.0.0.1:8802/i.txt; wget -q -O - http://127.0.0.1:8802/i.txt; curl --version | head -1 | cut -d' ' -f1,2
''', "network", timeout=180)
case("curl-https-net", G, "curl -sS -o /dev/null -w '%{http_code} %{ssl_verify_result}\\n' https://example.com; wget -q -O /dev/null https://example.com && echo wget-ok", "network", net=True, timeout=180)
case("openssl-basic", G, r'''
openssl version | cut -d' ' -f1; echo -n abc | openssl dgst -sha256; echo secret | openssl enc -aes-256-cbc -pbkdf2 -pass pass:k | openssl enc -d -aes-256-cbc -pbkdf2 -pass pass:k
echo -n abc | openssl dgst -sha512 | cut -c1-40; openssl rand -hex 8 | wc -c; openssl ecparam -name prime256v1 -genkey -noout | openssl ec -noout -check 2>&1 | tail -1
''', "openssl", timeout=180)
case("openssl-speed", G, "openssl speed -seconds 1 -bytes 1024 sha256 aes-128-cbc 2>&1 | grep -cE '^(sha256|aes-128-cbc) '", "openssl", timeout=200)
case("openssl-rsa", G, "openssl genrsa 2048 2>/dev/null | openssl rsa -check -noout 2>&1; openssl req -x509 -newkey rsa:2048 -nodes -keyout /tmp/k -out /tmp/c -subj /CN=x -days 1 2>/dev/null && openssl x509 -in /tmp/c -noout -subject", "openssl", timeout=300)
case("go-version", G, "go version | cut -d' ' -f1-3; go env GOARCH GOOS", "go", timeout=180)
case("go-build-run", G, r'''
mkdir -p /tmp/g && cd /tmp/g && cat > main.go <<'EOF'
package main
import ("fmt"; "sync"; "runtime")
func main(){ var wg sync.WaitGroup; var mu sync.Mutex; n:=0
 for i:=0;i<8;i++{ wg.Add(1); go func(){ defer wg.Done(); for j:=0;j<1000;j++{ mu.Lock(); n++; mu.Unlock() } }() }
 wg.Wait(); fmt.Println("go", n, runtime.GOARCH) }
EOF
export GOCACHE=/tmp/gocache GOFLAGS=-mod=mod GOPATH=/tmp/gopath CGO_ENABLED=0; go mod init x >/dev/null 2>&1; go build -o hello . && ./hello && file hello 2>/dev/null | cut -c1-30
''', "go", timeout=900)
case("go-run", G, r'''
mkdir -p /tmp/g && cd /tmp/g && printf 'package main\nimport "fmt"\nfunc main(){ fmt.Println("run ok") }\n' > m.go
export GOCACHE=/tmp/gocache GOPATH=/tmp/gopath CGO_ENABLED=0; go run m.go
''', "go", timeout=900)

# ----------------------------------------------------------------------------- node
N = "node"
case("node-e", N, r'''node -e "console.log(process.version.startsWith('v22'), process.arch, [3,1,2].sort().join(), JSON.stringify({a:1}), 2n**64n)"''', "node", timeout=180)
case("node-modules", N, r'''
cat > /tmp/a.js <<'EOF'
const fs=require('fs'), crypto=require('crypto'), zlib=require('zlib'), os=require('os'), path=require('path');
fs.writeFileSync('/tmp/x.txt','hello'.repeat(1000)); console.log(fs.statSync('/tmp/x.txt').size);
console.log(crypto.createHash('sha256').update('abc').digest('hex').slice(0,16), crypto.randomBytes(8).length);
console.log(zlib.gunzipSync(zlib.gzipSync(Buffer.from('z'.repeat(5000)))).length, path.join('/a','..','b'), os.arch());
setTimeout(()=>console.log('timer'),20); Promise.resolve().then(()=>console.log('micro')); process.nextTick(()=>console.log('tick'));
EOF
node /tmp/a.js
''', "node", timeout=240)
case("node-workers-http", N, r'''
cat > /tmp/w.js <<'EOF'
const {Worker,isMainThread,parentPort,workerData}=require('worker_threads'); const http=require('http');
if(isMainThread){ let done=0, sum=0; for(let i=0;i<3;i++){ const w=new Worker(__filename,{workerData:i}); w.on('message',m=>{sum+=m; if(++done==3){ console.log('workers',sum); srv(); }}); } }
else { let s=0; for(let i=0;i<1e5;i++) s+=i%7; parentPort.postMessage(s+workerData); }
function srv(){ const s=http.createServer((q,r)=>r.end('pong')).listen(8803,'127.0.0.1',()=>{ http.get('http://127.0.0.1:8803',r=>{ let d=''; r.on('data',c=>d+=c); r.on('end',()=>{console.log(d); s.close();}); }); }); }
EOF
node /tmp/w.js
''', "node", timeout=300)
case("node-jitless", N, r'''node --jitless -e "let s=0; for(let i=0;i<1e6;i++) s+=i; console.log(s)"''', "node", timeout=240)

# ----------------------------------------------------------------------------- java
J = "java"
case("java-version", J, "java -version 2>&1 | head -1 | cut -c1-30; javac -version 2>&1", "java", timeout=300)
case("java-xmx-version", J, "java -Xmx256m -Xss512k -XX:ReservedCodeCacheSize=32m -version 2>&1 | head -1 | cut -c1-30", "java", timeout=300)
case("java-hello", J, r'''
cd /tmp && cat > Hello.java <<'EOF'
import java.util.*; import java.util.stream.*;
public class Hello { public static void main(String[] a) throws Exception { System.out.println("hello " + IntStream.range(0,1000).sum());
 Thread[] t = new Thread[4]; int[] c = new int[1]; for (int i=0;i<4;i++){ t[i]=new Thread(() -> { for (int j=0;j<1000;j++) synchronized(c){ c[0]++; } }); t[i].start(); } for (Thread x: t) x.join(); System.out.println(c[0]); } }
EOF
javac Hello.java && java Hello
''', "java", timeout=900)
case("java-xint", J, r'''
cd /tmp && printf 'public class X { public static void main(String[] a){ long s=0; for(int i=0;i<1000000;i++) s+=i; System.out.println(s); } }\n' > X.java && javac X.java && java -Xint -XX:TieredStopAtLevel=0 X
''', "java", timeout=900)

# ----------------------------------------------------------------------------- rust
R = "rust"
case("rustc-hello", R, r'''
cd /tmp && cat > h.rs <<'EOF'
use std::collections::HashMap;
fn main(){ let mut m=HashMap::new(); for i in 0..100u32 { *m.entry(i % 7).or_insert(0)+=i; } let mut v: Vec<_>=m.into_iter().collect(); v.sort(); println!("hello {:?}", &v[..3]); }
EOF
rustc --version | cut -d' ' -f1; rustc -C opt-level=0 -o h h.rs && ./h
''', "rust", timeout=900)
case("cargo-build", R, r'''
cd /tmp && cargo new --vcs none -q demo >/dev/null 2>&1 && cd demo && cargo build --offline -q 2>&1 | tail -2; ./target/debug/demo
''', "rust", timeout=900)

# ----------------------------------------------------------------------------- alpine / apk
A = "alpine"
case("apk-info", A, "apk --version | cut -d' ' -f1,2; apk info | wc -l | awk '{print ($1>5)}'; cat /etc/alpine-release; busybox | head -1 | cut -d' ' -f1,2", "pkg")
case("apk-add-sqlite", A, "apk add -q sqlite 2>&1 | tail -2;  sqlite3 :memory: \"create table t(x); insert into t values (1),(2),(3); select sum(x), count(*) from t; select sqlite_version() > '3';\"", "pkg", timeout=300, net=True)
case("busybox-applets", A, "echo a b c | awk '{print $2}'; seq 1 10 | sed -n 3p; echo abc | md5sum; tar --version 2>&1 | head -1 | cut -c1-20; ls /bin | wc -l | awk '{print ($1>20)}'", "shell")

# ----------------------------------------------------------------------------- servers
case("nginx-localhost", "nginx", r'''
mkdir -p /tmp/ng/www && echo nginx-body > /tmp/ng/www/index.html
cat > /tmp/ng/nginx.conf <<'EOF'
pid /tmp/ng/n.pid; error_log /tmp/ng/e.log; worker_processes 2; daemon on;
events { worker_connections 64; }
http { access_log off; client_body_temp_path /tmp/ng/cb; proxy_temp_path /tmp/ng/pt; fastcgi_temp_path /tmp/ng/fc; uwsgi_temp_path /tmp/ng/uw; scgi_temp_path /tmp/ng/sc;
  server { listen 127.0.0.1:8804; root /tmp/ng/www; } }
EOF
nginx -v 2>&1 | cut -d/ -f1; nginx -t -c /tmp/ng/nginx.conf 2>&1 | tail -1 | cut -c1-60; nginx -c /tmp/ng/nginx.conf; sleep 2
bash -c 'exec 3<>/dev/tcp/127.0.0.1/8804; printf "GET / HTTP/1.0\r\n\r\n" >&3; head -1 <&3; tail -1 <&3'; nginx -c /tmp/ng/nginx.conf -s stop; sleep 1; echo stopped
''', "server", timeout=240)
case("redis-roundtrip", "redis", r'''
redis-server --ignore-warnings ARM64-COW-BUG --port 6390 --daemonize yes --save "" --appendonly no --bind 127.0.0.1 --logfile /tmp/r.log >/dev/null; sleep 2
redis-cli -p 6390 ping; redis-cli -p 6390 set k v; redis-cli -p 6390 get k; redis-cli -p 6390 incr n; redis-cli -p 6390 rpush l a b c >/dev/null; redis-cli -p 6390 lrange l 0 -1 | tr '\n' ' '; echo
redis-cli -p 6390 debug sleep 0 >/dev/null; redis-cli -p 6390 info server | grep -E '^(redis_version|arch_bits)' | tr -d '\r'; redis-cli -p 6390 shutdown nosave; sleep 1; echo down
''', "server", timeout=240)
case("postgres-initdb-query", "postgres", r'''
export PATH=/usr/lib/postgresql/16/bin:$PATH PGHOST=/tmp PGPORT=5433
initdb -D /tmp/pg -A trust >/tmp/initdb.log 2>&1; echo initdb=$?; tail -4 /tmp/initdb.log | head -3
pg_ctl -D /tmp/pg -o "-k /tmp -p 5433 -c listen_addresses= -c fsync=off -c shared_buffers=16MB" -l /tmp/pg.log -w -t 120 start >/dev/null 2>&1; echo start=$?
psql -d postgres -Atc "select 1+1, version() ~ 'aarch64'"; psql -d postgres -Atc "create table t as select i, md5(i::text) from generate_series(1,5000) i; select count(*), max(i) from t; select sum(length(md5)) from t"
pg_ctl -D /tmp/pg stop -m fast -w >/dev/null 2>&1; echo stop=$?
''', "server", user="postgres", timeout=900)
