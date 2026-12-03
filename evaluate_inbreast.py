"""Evaluate pretrained FPN-AbMIL or FPN-SetTrans on prepared INbreast lesion-positive images.
Uses the paper's model, data loader, heatmap and AP functions directly.
Written for this experiment; not an official author script.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


LESION_LABELS = {'mass': 'Mass', 'calcification': 'Suspicious_Calcification'}


def model_args(data, clip, lesion='mass'):
    # Exact architecture choices from the authors' Load_checkpoints.ipynb;
    # online feature extraction is needed for new images.
    if lesion not in LESION_LABELS:
        raise ValueError(f'Unknown lesion: {lesion}')
    args = SimpleNamespace(
        data_dir=data, img_dir='images_png', csv_file='inbreast_grouped.csv',
        dataset='INbreast', label=LESION_LABELS[lesion], n_class=1, train=False,
        roi_eval=True, roi_eval_set='test', roi_eval_scheme='all_roi',
        img_size=[1520,912], patch_size=512, overlap=[0.75],
        mean=0.3089279, std=0.25053555408335154,
        clip_chk_pt_path=str(clip), arch='upmc_breast_clip_det_b5_period_n_ft',
        model_type='Classifier', feat_dim=352, feature_extraction='online',
        training_mode='frozen', mil_type='pyramidal_mil', nested_model=False,
        multi_scale_model='fpn', fpn_dim=256, upsample_method='nearest', norm_fpn=False,
        drop_classhead=0.0, map_prob_func='softmax', type_mil_encoder='mlp',
        fcl_encoder_dim=256, fcl_dropout=0.25, pooling_type='gated-attention',
        deep_supervision=True, type_scale_aggregator='gated-attention',
        fcl_attention_dim=128, drop_attention_pool=0.25, scales=[16,32,128],
        quantile_threshold=0.95, roi_attention_threshold=0.5, max_bboxes=100,
        min_area=1024, iou_threshold=0.25, iou_method='iou', ap_method='area',
        batch_size=1, num_workers=0, data_aug=False, visualize_num_images=0,
        seed=10)
    if lesion == 'calcification':
        # FPN-SetTrans checkpoint, not the FPN-AbMIL mass architecture.
        args.type_mil_encoder = 'isab'
        args.pooling_type = 'pma'
        args.isab_num_heads = 4
        args.num_encoder_blocks = 2
        args.pma_num_heads = 1
        args.drop_mha = 0.0
        args.trans_layer_norm = True
    return args


def check_preparation(data, lesion):
    """Reject mixing the mass and calcification datasets before model loading."""
    if not (data/'READY.txt').is_file():
        raise ValueError('Preparation did not finish successfully; missing READY.txt')
    manifest = data/'preparation.json'
    if not manifest.is_file():
        raise ValueError('Missing preparation.json; rerun the updated prepare_inbreast.py in a new folder')
    meta = json.loads(manifest.read_text())
    if meta.get('lesion') != lesion or meta.get('label') != LESION_LABELS[lesion]:
        raise ValueError(f'Prepared dataset lesion {meta.get("lesion")} does not match --lesion {lesion}')
    valid_modes = {'mass'} if lesion == 'mass' else {'cluster', 'individual'}
    if meta.get('annotation_mode') not in valid_modes or meta.get('positive_only') is not True:
        raise ValueError('Invalid preparation annotation mode')
    if (meta.get('width'), meta.get('height')) != (912, 1520):
        raise ValueError('Prepared image dimensions do not match model')
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--clip', type=Path, required=True, help='Original Mammo-CLIP B2 checkpoint .tar')
    p.add_argument('--lesion', choices=LESION_LABELS, default='mass')
    p.add_argument('--checkpoint', type=Path, required=True, help='Original FPN-AbMIL (mass) or FPN-SetTrans (calcification) .pth')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--save-maps', action='store_true', help='Save continuous float32 heatmaps (compressed NPZ)')
    p.add_argument('--previews', type=int, default=5)
    opt = p.parse_args()
    for key in ['repo','data','clip','checkpoint','out']:
        setattr(opt,key,getattr(opt,key).resolve())
    if not (opt.repo/'MIL'/'roi_eval.py').is_file():
        p.error('--repo must be the authors’ repository root')
    try:
        meta = check_preparation(opt.data, opt.lesion)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if not opt.clip.is_file() or not opt.checkpoint.is_file():
        p.error('Both checkpoint paths must refer to existing files')
    if opt.out.exists():
        p.error('Use a new result folder')
    if opt.previews < 0:
        p.error('--previews must be >= 0')
    # Avoid importing main.py: it hardcodes a CUDA device and calls CUDA on CPU.
    sys.path.insert(0, str(opt.repo))
    os.environ.setdefault('MPLBACKEND','Agg')
    # The official loader may need non-tensor checkpoint metadata. ONLY use
    # the two trusted original author checkpoints; pickle can execute code.
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
    import torch
    import numpy as np
    import pandas as pd
    from PIL import Image
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from torchvision.transforms import ToTensor, Normalize
    import torch.nn.functional as F
    from Datasets.dataset_utils import MIL_dataloader, pad_image as loader_pad
    from MIL import build_model
    from MIL import roi_eval as roi
    from utils.generic_utils import seed_all

    args = model_args(opt.data, opt.clip, opt.lesion)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if opt.device=='auto' else opt.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('CUDA not available')
    args.device = str(device)
    seed_all(args.seed)
    print('Device:', device)
    opt.out.mkdir(parents=True)
    (opt.out/'previews').mkdir()
    if opt.save_maps:
        (opt.out/'heatmaps').mkdir()
    (opt.out/'settings.json').write_text(json.dumps({**vars(args), 'lesion': opt.lesion, 'annotation_mode': meta['annotation_mode'], 'checkpoint': str(opt.checkpoint)}, default=str, indent=2))
    df = pd.read_csv(opt.data/args.csv_file, dtype={'patient_id':str,'image_id':str})
    df = df[df['split']=='test'].reset_index(drop=True)
    if len(df) != meta['image_count'] or args.label not in df or not df[args.label].eq(1).all():
        raise RuntimeError('CSV does not match preparation metadata or lesion labels')
    loader = MIL_dataloader(df, 'test', args)
    if not len(loader) or len(loader.dataset)!=len(df):
        raise RuntimeError('Unexpected image count in authors’ loader')

    # The original model builder loads Mammo-CLIP weights first.
    model = build_model(args)
    # Confirm the online backbone has actually received the checkpoint weights.
    clip_state = torch.load(opt.clip, map_location='cpu', weights_only=False)['model']
    backbone = model.inst_encoder.backbone
    expected = {k.removeprefix('image_encoder.'):v for k,v in clip_state.items() if k.startswith('image_encoder.')}
    backbone_state = backbone.state_dict()
    common = set(expected) & set(backbone_state)
    bad = [k for k in common if not torch.equal(backbone_state[k].cpu(), expected[k].cpu().to(backbone_state[k].dtype))]
    # Require every trainable backbone tensor other than unused classifier head.
    missing_backbone = [k for k,_ in backbone.named_parameters() if k not in expected and not k.startswith(('_fc.','classifier.'))]
    if not common or bad or missing_backbone:
        raise RuntimeError(f'Backbone checkpoint mismatch: matched={len(common)}, unequal={bad}, missing={missing_backbone}')
    del clip_state, expected, backbone_state
    checkpoint = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    load = model.load_state_dict(checkpoint['model'], strict=False)
    # Offline MIL checkpoint legitimately omits the separately loaded backbone.
    missing = [k for k in load.missing_keys if not k.startswith('inst_encoder.backbone.')]
    if missing or load.unexpected_keys:
        raise RuntimeError(f'MIL checkpoint mismatch: missing={missing}, unexpected={load.unexpected_keys}')
    if any(k.startswith('inst_encoder.backbone.') for k in checkpoint['model']):
        print('Note: MIL checkpoint also contains backbone keys and overrides those weights.')
    (opt.out/'checkpoint_check.json').write_text(json.dumps({'matched_backbone_keys':len(common),'missing_mil_keys':list(load.missing_keys),'unexpected_mil_keys':list(load.unexpected_keys)},indent=2))
    del checkpoint
    model.requires_grad_(False)
    model.is_training=False
    model.to(device).eval()
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))

    scales = [*args.scales, 'aggregated']
    stats = {s: [np.empty(0),np.empty(0),np.empty(0)] for s in scales} # scores, FP, TP
    records, total_boxes = [], 0
    with torch.no_grad():
        for i, data in enumerate(loader):
            info = data['bag_info'][0]
            path = Path(info['img_dir'])
            image = Image.open(path).convert('RGB')
            image_tensor = ToTensor()(image)
            # Ground truth boxes returned by the loader already include its padding.
            # Recompute that SAME padding to align the breast mask and saved maps.
            _, padding = loader_pad(Normalize(args.mean,args.std)(image_tensor), args.patch_size,args.mean,args.std)
            left,right,top,bottom = padding
            mask = F.pad(roi.Segment(image_tensor), padding, value=0)
            if tuple(mask.shape)!=(info['img_height'],info['img_width']) or not mask.any():
                raise RuntimeError(f'Invalid mask or padding for {path.name}')
            boxes = np.asarray(data['boxes'],dtype=float).reshape(-1,4)
            total_boxes += len(boxes)
            inputs = data['x'].to(device)
            probability, maps = roi.Compute_Heatmaps_patches(model,inputs,data['coords'],info,False,mask,device,args)
            if set(maps)!=set(scales):
                raise RuntimeError(f'Unexpected heatmap keys: {maps.keys()}')
            record = {'image_id':path.name,'lesion':opt.lesion,'annotation_mode':meta['annotation_mode'],f'{opt.lesion}_probability':float(probability.detach().cpu().item()),'ground_truth_boxes_padded':json.dumps(boxes.tolist()),'padding_lrtb':json.dumps(list(padding))}
            arrays = {}
            for s in scales:
                heat = maps[s]['heatmap'].detach().cpu().numpy().astype(np.float32)
                if not np.isfinite(heat).all():
                    raise RuntimeError(f'Nonfinite heatmap: {path.name}, scale {s}')
                detections = maps[s]['pred_bboxes']
                if detections is None:
                    detections=[]
                detections = np.asarray(detections,dtype=float).reshape(-1,5)
                if not np.isfinite(detections).all():
                    raise RuntimeError(f'Nonfinite detection: {path.name}, scale {s}')
                scores,fp,tp=stats[s]
                scores,ious,fp,tp=roi.evaluate_metrics(boxes,detections,scores,fp,tp,args.iou_threshold,args.iou_method)
                stats[s]=[scores,fp,tp]
                record[f'best_iou_{s}']=float(np.max(ious)) if len(ious) else 0.0
                record[f'predicted_boxes_{s}_padded']=json.dumps(detections.tolist())
                # Remove padding for downstream use alongside the prepared PNG.
                arrays[str(s)]=heat[top:top+image.height,left:left+image.width]
                if arrays[str(s)].shape!=(1520,912):
                    raise RuntimeError('Unexpected unpadded heatmap shape')
            if opt.save_maps:
                np.savez_compressed(opt.out/'heatmaps'/f'{path.stem}.npz', **arrays)
            if i < opt.previews:
                fig,axes=plt.subplots(1,2,figsize=(9,8))
                for ax in axes:
                    ax.imshow(image); ax.axis('off')
                axes[0].set_title(f'Ground truth {meta["annotation_mode"]} boxes')
                axes[1].imshow(arrays['aggregated'],cmap='jet',alpha=.40,vmin=0,vmax=1)
                axes[1].set_title(f'Predicted boxes | best IoU {record["best_iou_aggregated"]:.3f}')
                for ax,bb,color in [(axes[0],boxes,'lime'),(axes[1],np.asarray(json.loads(record['predicted_boxes_aggregated_padded'])).reshape(-1,5),'yellow')]:
                    for x0,y0,x1,y1,*_ in bb:
                        ax.add_patch(Rectangle((x0-left,y0-top),x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=1.4))
                    ax.set_xlim(0,image.width); ax.set_ylim(image.height,0)
                fig.tight_layout(); fig.savefig(opt.out/'previews'/path.name,dpi=130); plt.close(fig)
            records.append(record)
            print(f'{i+1}/{len(loader)} {path.name}: IoU={record["best_iou_aggregated"]:.3f}')
            del inputs, data, maps, arrays
    result={}
    for s,(scores,fp,tp) in stats.items():
        order=np.argsort(-scores)
        tp,fp=np.cumsum(tp[order]),np.cumsum(fp[order])
        recall=tp/total_boxes
        precision=tp/np.maximum(tp+fp,np.finfo(np.float16).eps)
        ap,_=roi._compute_ap(recall,precision,args.ap_method)
        result[str(s)]=float(ap)
    pd.DataFrame([{'lesion':opt.lesion,'annotation_mode':meta['annotation_mode'],'image_count':len(records),'ground_truth_box_count':total_boxes,**result}]).to_csv(opt.out/'roi_eval_results.csv',index=False)
    pd.DataFrame(records).to_csv(opt.out/'per_image_results.csv',index=False)
    (opt.out/'COMPLETE.txt').write_text(f"{len(records)} images, {total_boxes} {meta['annotation_mode']} boxes. Positive-only AP@0.25.\n")
    print('AP@0.25:',result)


if __name__=='__main__':
    main()
