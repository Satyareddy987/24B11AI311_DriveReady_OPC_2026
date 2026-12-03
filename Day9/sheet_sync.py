"""Manually sync approved local orders to an authorised test Google Sheet."""
import csv,os,gspread
from pathlib import Path
if __name__=='__main__':
    sheet=gspread.service_account(filename=os.environ['GOOGLE_APPLICATION_CREDENTIALS']).open_by_key(os.environ['SHEET_ID']).worksheet('Orders')
    with Path(__file__).with_name('orders.csv').open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); headers=reader.fieldnames; rows=list(reader)
    existing=sheet.get_all_values()
    if not existing: sheet.append_row(headers)
    elif existing[0]!=headers: raise ValueError('Orders sheet headers do not match')
    ids={r[0] for r in existing[1:] if r}
    for r in rows:
        if r['status']=='APPROVED' and r['order_id'] not in ids:
            sheet.append_row([r[h] for h in headers],value_input_option='RAW'); ids.add(r['order_id'])
