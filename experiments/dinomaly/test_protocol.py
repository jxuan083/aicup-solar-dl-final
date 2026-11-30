import json
from pathlib import Path
import tempfile
import unittest

from protocol import deterministic_limit, partitions, records
from make_splits import generate


class ProtocolTests(unittest.TestCase):
    def split(self):
        return {"split":{f"i{i}":"train" if i<10 else "val" for i in range(12)},
                "groups":{f"i{i}":f"g{i}" for i in range(12)}}

    def test_calibration_is_scene_disjoint_and_train_only(self):
        split=self.split()
        fit,cal,val=partitions(split)
        self.assertEqual(set(fit+cal),{f"i{i}" for i in range(10)})
        self.assertEqual(set(val),{"i10","i11"})
        groups=lambda ids:{split["groups"][i] for i in ids}
        self.assertFalse(groups(fit)&groups(cal))
        self.assertFalse(groups(fit+cal)&groups(val))
        self.assertEqual((fit,cal,val),partitions(split))

    def test_outer_scene_leakage_fails(self):
        split=self.split();split["groups"]["i11"]="g0"
        with self.assertRaisesRegex(ValueError,"leakage"):
            partitions(split)

    def test_embedding_group_mapping_cannot_replace_official_groups(self):
        split=self.split()
        official={k:"organizer_"+v for k,v in split["groups"].items()}
        with self.assertRaisesRegex(ValueError,"organizer"):
            partitions(split, official_groups=official)

    def test_normal_fit_excludes_cracks_and_preserves_annotation_indices(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"i0.json").write_text("\ufeff" + json.dumps({"shapes":[
                {"label":"crack","points":[[0,0],[1,0],[1,1]]},
                {"label":"solar_panel","reason":"正常面板", "points":[[2,2],[3,2],[3,3]]}]},
                ensure_ascii=False), encoding="utf-8")
            normal=records(p,["i0"],normals_only=True)
            self.assertEqual(len(normal),1)
            self.assertEqual(normal[0]["label"],0)
            self.assertEqual(normal[0]["object_index"],1)
            self.assertEqual(len(records(p,["i0"])),2)

    def test_normal_subsample_does_not_depend_on_input_order(self):
        rows=[{"file_id":f"i{i}","object_index":0} for i in range(20)]
        self.assertEqual(deterministic_limit(rows,5,1),deterministic_limit(rows[::-1],5,1))

    def test_generated_folds_cover_each_image_once_without_group_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);csv=p/"groups.csv"
            csv.write_text("frame_id,group\n"+"".join(
                f"i{g}_{i},g{g}\n" for g,n in enumerate((4,3,2,2,1)) for i in range(n)))
            generate(csv,p/"folds")
            val_ids=[]
            for k in range(4):
                fold=json.loads((p/f"folds/ck_fold{k}.json").read_text())
                groups=fold["groups"]
                train={groups[i] for i,v in fold["split"].items() if v=="train"}
                val={groups[i] for i,v in fold["split"].items() if v=="val"}
                self.assertFalse(train&val)
                val_ids.extend(i for i,v in fold["split"].items() if v=="val")
            self.assertEqual(len(val_ids),12)
            self.assertEqual(len(set(val_ids)),12)


if __name__=="__main__":
    unittest.main()
