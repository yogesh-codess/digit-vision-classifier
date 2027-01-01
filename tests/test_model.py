import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from model import dataset,partitions,fit_evaluate,predict
from server import make_handler

class TestVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.metrics,cls.samples=fit_evaluate()
        cls.threshold=cls.metrics["abstention_policy"]["threshold"]

    def test_data(self):
        X,y=dataset()
        self.assertEqual(X.shape,(1797,64))
        self.assertEqual(len(y),1797)

    def test_split(self):
        X,y=dataset()
        a,b,c,*_=partitions(X,y)
        self.assertEqual(len(a)+len(b)+len(c),len(X))

    def test_metrics(self):
        self.assertGreater(self.metrics["test"]["accuracy"],.85)
        self.assertTrue(0<=self.metrics["test"]["coverage"]<=1)
        self.assertGreaterEqual(self.threshold,.65)
        self.assertGreater(self.metrics["noise_stress_test"]["1.0"]["accuracy"],.80)
        self.assertEqual(sum(map(sum,self.metrics["confusion_matrix"])),360)

    def test_blank(self):
        self.assertTrue(predict(self.model,self.threshold,[0]*64)["abstained"])

    def test_reject_invalid(self):
        for value in ([1]*63,[17]*64,[float("nan")]*64,["1"]*64,[True]*64):
            with self.assertRaises(ValueError):
                predict(self.model,self.threshold,value)

    def test_prediction(self):
        result=predict(self.model,self.threshold,self.samples[0]["pixels"])
        self.assertAlmostEqual(sum(x["value"] for x in result["probabilities"]),1.,places=6)
        self.assertIn(result["candidate"],range(10))

    def test_http_api(self):
        handler=make_handler(self.model,self.threshold,self.metrics,self.samples,"<p>Vision</p>")
        with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            try:
                base=f"http://127.0.0.1:{server.server_port}"
                with urlopen(base+"/api/metrics",timeout=4) as response:
                    self.assertEqual(json.load(response)["rows"],1797)
                req=Request(base+"/api/predict",data=json.dumps({"pixels":self.samples[0]["pixels"]}).encode(),headers={"Content-Type":"application/json"})
                with urlopen(req,timeout=4) as response:
                    self.assertIn("confidence",json.load(response))
                invalid=Request(base+"/api/predict",data=b'{"pixels":[]}',headers={"Content-Type":"application/json"})
                with self.assertRaises(HTTPError) as error:
                    urlopen(invalid,timeout=4)
                self.assertEqual(error.exception.code,400)
            finally:
                server.shutdown()
                worker.join()
