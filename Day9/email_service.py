"""Send a selected approved order to a verified, consenting test recipient."""
import csv,os,smtplib,sys
from pathlib import Path
from email.message import EmailMessage
if __name__=='__main__':
    oid,recipient=sys.argv[1:3]
    with Path(__file__).with_name('orders.csv').open(newline='',encoding='utf-8') as f:
        order=next(r for r in csv.DictReader(f) if r['order_id']==oid and r['status']=='APPROVED')
    msg=EmailMessage(); msg['From']=os.environ['GMAIL_ADDRESS']; msg['To']=recipient; msg['Subject']='Fresh Mart order record'
    msg.set_content(str(order)+'\nStaff must confirm fulfilment.')
    if input(f'Send to {recipient}? (yes/no): ')=='yes':
        with smtplib.SMTP_SSL('smtp.gmail.com',465) as s:
            s.login(os.environ['GMAIL_ADDRESS'],os.environ['GMAIL_APP_PASSWORD']); s.send_message(msg)
