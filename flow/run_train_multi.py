# Continue PoE-GAN training for EP epochs from the checkpoint set in the notebook.
# runs the cells of notebooks/train_poegan.ipynb that build the model and
# load the checkpoint, then trains and saves a full checkpoint (with optimizer states)
# every SAVE_EVERY epochs. Run from the repository root.
# args: device EP csv tag [resume checkpoint]
import sys, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import torch

def main():
    DEV = sys.argv[1]; EP = int(sys.argv[2]); CSV = sys.argv[3]; TAG = sys.argv[4]
    SAVE_EVERY = int(os.environ.get('SAVE_EVERY', '100'))
    sys.path.insert(0, 'src')
    nb = json.load(open("notebooks/train_poegan.ipynb"))
    clean = lambda c: "".join(l for l in c['source'] if not l.lstrip().startswith(('%', '!'))).replace('cuda:0', f'cuda:{DEV}')
    ns = {'__name__': '__main__', 'plt': plt}
    # (the notebook's own training loop is not run)
    for i in [2, 3, 4, 6, 8, 12, 13, 14, 16, 18, 20, 27]:
        exec(compile(clean(nb['cells'][i]), f'<c{i}>', 'exec'), ns)
        if i == 2:
            from pathlib import Path; ns['CSV_PATH'] = Path(CSV); print("CSV ->", CSV, flush=True)
        if i == 4:
            ns['device'] = torch.device(f'cuda:{DEV}')
    base_start = ns['start_epoch']
    # optional 5th arg: resume from a checkpoint written by this script
    RESUME = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None
    if RESUME:
        rc = torch.load(RESUME, map_location=ns['device'], weights_only=False)
        ns['generator'].load_state_dict(rc['generator_state_dict'])
        ns['discriminator'].load_state_dict(rc['discriminator_state_dict'])
        ns['g_optimizer'].load_state_dict(rc['g_optimizer_state_dict'])
        ns['d_optimizer'].load_state_dict(rc['d_optimizer_state_dict'])
        ns['g_ema'].load_state_dict(rc['g_ema'])
        ns['start_epoch'] = rc['epoch'] + 1
        ns['resume_global_step'] = rc['step']
        # learning rates of the continue-training cell
        ns['g_optimizer'].param_groups[0]['lr'] = 0.5e-3; ns['g_optimizer'].param_groups[1]['lr'] = 1.0e-3
        ns['d_optimizer'].param_groups[0]['lr'] = 0.2e-3; ns['d_optimizer'].param_groups[1]['lr'] = 0.2e-3
        print(f"[{TAG}] RESUMED from {RESUME} -> start_epoch={rc['epoch']+1}", flush=True)
    g = ns; CK = g['CHECKPOINT_DIR']
    gstep = g['resume_global_step']; start = g['start_epoch']
    END = base_start + EP
    print(f"[{TAG}] start_epoch={start} END={END} save_every={SAVE_EVERY} device=cuda:{DEV}", flush=True)
    for epoch in range(start, END):
        avg, gstep = g['train_epoch'](
            generator=g['generator'], discriminator=g['discriminator'], dataloader=g['dataloader'],
            g_optimizer=g['g_optimizer'], d_optimizer=g['d_optimizer'], loss_fn=g['loss_fn'],
            device=g['device'], epoch=epoch, global_step=gstep,
            g_scheduler=g['g_scheduler'], d_scheduler=g['d_scheduler'], g_ema=g['g_ema'],
            diffaug_policy=g['config']['diffaug_policy'], dino_loss_fn=g['dino_loss_fn'],
            lambda_dino=g['config']['lambda_dino'])
        if (epoch + 1) % SAVE_EVERY == 0:
            path = CK / f"poegan_checkpoint_epoch{epoch}_{TAG}.pt"
            if path.exists():
                print(f"[{TAG}] not overwriting {path.name}", flush=True)
            else:
                torch.save({'epoch': epoch, 'step': gstep,
                            'generator_state_dict': g['generator'].state_dict(),
                            'discriminator_state_dict': g['discriminator'].state_dict(),
                            'g_optimizer_state_dict': g['g_optimizer'].state_dict(),
                            'd_optimizer_state_dict': g['d_optimizer'].state_dict(),
                            'g_ema': g['g_ema'].state_dict(),
                            'config': g['config'],
                            'metrics': {'g_loss': avg['g_loss'], 'd_loss': avg['d_loss']}}, path)
                print(f"[{TAG}] saved {path.name}  g={avg['g_loss']:.3f} d={avg['d_loss']:.3f}", flush=True)
    print(f"[{TAG}] DONE ({start}->{start+EP-1})", flush=True)

if __name__ == '__main__':
    main()
