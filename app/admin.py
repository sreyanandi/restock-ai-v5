"""Run solely from trusted server shell; no public administrator endpoint."""
import argparse,getpass
from .database import connect,init,lock_org,one,hashpass,now
from .operations import invite,email_valid
from .config import ORIGIN,SMTP_ENABLED
def main():
    p=argparse.ArgumentParser(description='Trusted ReStock deployment administrator')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('invite-owner');q.add_argument('--email',required=True);q.add_argument('--business',required=True)
    q=sub.add_parser('reset-password');q.add_argument('--email',required=True)
    sub.add_parser('mail-status')
    q=sub.add_parser('retry-mail');q.add_argument('--id',type=int,required=True)
    args=p.parse_args();init()
    if args.command=='mail-status':
        from .database import rows
        with connect() as c:
            for r in rows(c,'SELECT id,recipient,subject,status,attempts,last_error,created FROM outbox ORDER BY id DESC LIMIT 50'):print(r)
        return
    if args.command=='retry-mail':
        with connect() as c:
            lock_org(c,0);r=one(c,'SELECT status FROM outbox WHERE id=?',(args.id,))
            if not r or r['status']!='failed':raise SystemExit('Only failed messages can be retried')
            c.execute("UPDATE outbox SET status='pending',attempts=0,next_attempt=?,last_error=NULL WHERE id=?",(now(),args.id))
        print('Retry queued');return
    email=args.email.strip().lower()
    if not email_valid(email):raise SystemExit('Invalid email')
    if args.command=='invite-owner':
        name=args.business.strip()
        if not name or len(name)>120:raise SystemExit('Enter valid verified business name')
        with connect() as c:
            lock_org(c,0)
            c.execute("UPDATE invitations SET used=? WHERE email=? AND role='owner' AND used IS NULL",(now(),email))
            r=invite(c,email,'owner',business=name)
        print('Verified business invitation (one-time, 72 hours):',r['link'])
        print('Email queued:',r['email_queued'])
        print('Share only through a trusted channel with the verified business owner.')
    else:
        pw=getpass.getpass('New password (owner identity verified out of band): ')
        if len(pw)<10 or len(pw)>128:raise SystemExit('Password must be 10–128 characters')
        if pw!=getpass.getpass('Confirm password: '):raise SystemExit('Mismatch')
        with connect() as c:
            lock_org(c,0)
            u=one(c,'SELECT id,org FROM users WHERE email=?',(email,))
            if not u:raise SystemExit('Account not found')
            c.execute('UPDATE users SET password=? WHERE id=?',(hashpass(pw),u['id']))
            c.execute('DELETE FROM sessions WHERE user_id=?',(u['id'],))
            c.execute('INSERT INTO audit(org,action,detail,created) VALUES(?,?,?,?)',(u['org'],'Admin credential recovery','Sessions revoked',now()))
        print('Password reset; all sessions revoked.')
if __name__=='__main__':main()
