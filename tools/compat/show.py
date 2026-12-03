import json,sys
d=json.load(open(sys.argv[1]))
for r in d['results']:
    print("==",r['id'],"qemu",r['qemu']['rc'],r['qemu']['secs'], "|", r['qemu']['stderr_head'][:150].replace("\n","//"))
    for e in d['meta']['engines']:
        x=r[e]
        if x['verdict']!='pass': print("  ",e,x['verdict'],x['rc'],x['secs'],x.get('area'),'|',x['divergence'][:200],'|',x['stderr_tail'][-300:].replace("\n","//"),'|DIAG',x.get('diag','')[:300].replace("\n","//"))
