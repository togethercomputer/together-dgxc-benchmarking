import sys,yaml,subprocess,json
w=yaml.safe_load(open(sys.argv[1])); p=dict(a.split("=",1) for a in sys.argv[2:])
for x in w["spec"]["arguments"]["parameters"]:
    if x["name"] in p: x["value"]=p.pop(x["name"])
assert not p, f"unknown params {p}"
out=subprocess.run(["kubectl","create","-f","-","-o","jsonpath={.metadata.name}"],input=json.dumps(w),capture_output=True,text=True)
print(out.stdout or out.stderr)
