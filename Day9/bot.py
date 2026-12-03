import os
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from task import chat, freshmart_graph, Command
OWNER=int(os.environ['OWNER_ID'])
pending={}
async def start(update,context):
    await update.message.reply_text('Fresh Mart AI: send a product enquiry or order request.')
async def message(update,context):
    result,config=chat(update.message.text)
    if result.get('__interrupt__'):
        oid=result['order']['order_id']; pending[oid]=(config,update.effective_chat.id)
        await update.message.reply_text(result['reply']+'; waiting for staff approval.')
        await context.bot.send_message(OWNER,result['reply']+'\n/approve '+oid+' or /decline '+oid)
    else: await update.message.reply_text(result.get('reply',''))
async def decide(update,context):
    if update.effective_user.id!=OWNER: return
    if len(context.args)!=1 or context.args[0] not in pending:
        await update.message.reply_text('Unknown pending order.'); return
    oid=context.args[0]; config,customer=pending[oid]
    yes=update.message.text.split()[0].split('@')[0]=='/approve'
    result=freshmart_graph.invoke(Command(resume='yes' if yes else 'no'),config)
    pending.pop(oid,None)
    await context.bot.send_message(customer,result['reply'])
    await update.message.reply_text(result['reply'])
app=Application.builder().token(os.environ['TELEGRAM_BOT_TOKEN']).build()
app.add_handler(CommandHandler('start',start))
app.add_handler(CommandHandler(['approve','decline'],decide))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND,message))
if __name__=='__main__': app.run_polling()
