"""No external email is sent by these tests."""
import os,unittest
from unittest.mock import patch
from app.worker import brevo_send
class CloudTransport(unittest.TestCase):
    @patch('httpx.post')
    def test_provider_payload(self,post):
        post.return_value.json.return_value={'messageId':'fake-ack'}
        with patch.dict(os.environ,{'SMTP_FROM':'sender@example.test','BREVO_API_KEY':'fake-key'}):
            brevo_send({'subject':'Verify','recipient':'owner@example.test','body':'one-time link'})
        args,kwargs=post.call_args
        self.assertEqual(args[0],'https://api.brevo.com/v3/smtp/email');self.assertEqual(kwargs['json']['to'],[{'email':'owner@example.test'}]);self.assertFalse(kwargs['follow_redirects']);post.return_value.raise_for_status.assert_called_once()
    @patch('httpx.post')
    def test_no_ack(self,post):
        post.return_value.json.return_value={}
        with patch.dict(os.environ,{'SMTP_FROM':'sender@example.test','BREVO_API_KEY':'fake-key'}):
            with self.assertRaises(RuntimeError):brevo_send({'subject':'Verify','recipient':'owner@example.test','body':'token'})
if __name__=='__main__':unittest.main()
