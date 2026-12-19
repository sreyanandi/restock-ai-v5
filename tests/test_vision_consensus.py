import io,json,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from app.vision import decide,inspect,checked_scores,ModelUnavailable,run_inspection,INFERENCE_SLOT,model_smoke
from scripts.evaluate_inference import evaluate,benchmark

class VisionConsensus(unittest.TestCase):
    def test_score_class_order(self):
        self.assertAlmostEqual(checked_scores([.8,.2],('visibly spoiled','fresh-looking')),.8)
        for scores in ([.2,.2],[np.nan,1],[-.1,1.1]):
            with self.assertRaises(ModelUnavailable):checked_scores(scores)

    def test_disagreement_and_view_veto(self):
        # Reproduces the key disagreement pattern (rounded) from the user's
        # apple screenshot, without storing the private photo in the project.
        raw={'standard':dict(rf=.346,mlp=.999,cnn=.045),'whole_photo':dict(rf=.354,mlp=.973,cnn=.712)}
        self.assertEqual(decide(raw)[:2],('uncertain',None))
        self.assertEqual(decide({'standard':dict(rf=.1,mlp=.05,cnn=.05)})[0],'fresh-looking')
        self.assertEqual(decide({'standard':dict(rf=.1,mlp=.05,cnn=.05),'whole_photo':dict(rf=.1,mlp=.05,cnn=.85)})[0],'uncertain')
        self.assertEqual(decide({'standard':dict(rf=.8,mlp=.7,cnn=.2)})[0],'visibly spoiled')
        with self.assertRaises(ModelUnavailable):decide({'standard':dict(rf=.1,mlp=.05)})

    def test_low_quality_abstains(self):
        for img in (Image.new('RGB',(128,128),'gray'),Image.new('RGB',(32,32),'red')):
            r=inspect(img,'apple')
            self.assertEqual(r['result'],'uncertain')
            self.assertIsNone(r['confidence'])
            self.assertEqual(r['model_scores'],[])

    def test_focus_never_changes_final_decision(self):
        img=Image.open(next(Path('data/vision_samples').glob('apple_1_*.jpg')))
        auto=inspect(img,'apple','auto')
        self.assertEqual(len(auto['model_scores']),3)
        for code in ('mlp','rf','cnn'):
            r=inspect(img,'apple',code)
            self.assertEqual(r['result'],auto['result'])
            self.assertEqual(r['model_scores'],auto['model_scores'])

    def test_busy_does_not_silently_fallback(self):
        self.assertTrue(INFERENCE_SLOT.acquire(blocking=False))
        try:
            with self.assertRaises(TimeoutError):run_inspection(Image.new('RGB',(128,128)),'apple')
        finally:INFERENCE_SLOT.release()

    def test_all_models_execute(self):
        self.assertEqual(model_smoke(),dict(mlp=True,rf=True,cnn=True,forecast=True,transfer=True))

    def test_original_holdout_recheck(self):
        expected=json.loads(Path('models/metrics.json').read_text())['vision']['consensus']
        actual=evaluate(benchmark(),'original 96-image benchmark holdout')
        self.assertEqual(actual['ensemble'],expected['ensemble'])
        self.assertEqual(actual['single_model_argmax_on_scored_images'],expected['single_model_argmax_on_scored_images'])
        self.assertEqual(actual['per_fruit'],expected['per_fruit'])
        self.assertEqual(actual['ensemble']['images'],96)
        print('Consensus original holdout:',actual['ensemble'])

if __name__=='__main__':unittest.main()
