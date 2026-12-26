import argparse
from .db import connect,execute,init
p=argparse.ArgumentParser();p.add_argument("email");p.add_argument("--role",choices=["researcher","specialist"],required=True);a=p.parse_args()
init()
with connect() as db:
    r=execute(db,"SELECT id FROM users WHERE email=?",(a.email.lower(),)).fetchone()
    if not r:raise SystemExit("Register the account first.")
    execute(db,"UPDATE users SET role=? WHERE id=?",(a.role,r["id"]))
print("Role updated locally.")
