// NVIDIA BioNeMo — ESM2 fine-tuning form. Port of the Streamlit finetune tab.
import { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'

import { api } from '@/api/client'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import { RunSearchSection } from '@/components/RunSearchSection'
import type { DBRunRow } from '@/types/api'

// Reviewed against bionemo_finetune_esm.yml (serverless GPU_1xA10), notebooks/bionemo_esm_finetune.py
// and services/bionemo.py. Corrections vs the old subtitle: the encoder is FROZEN (only the MLP head
// trains, not a full fine-tune), and the "Use LoRA" flag is logged to the run but never applied.
const FINETUNE_INFO: ScreenInfo = {
  whatItDoes:
    'Fine-tunes NVIDIA’s ESM-2 protein language model on your labeled sequences. The ESM-2 encoder stays frozen; only a small MLP head is trained on top of it.',
  howItWorks: [
    'Load ESM-2 (650M or 3B) from Hugging Face, on Transformer Engine where available',
    'Freeze the encoder and mean-pool its per-residue embeddings per sequence',
    'Train the MLP head (regression or classification) on the train CSV with the HF Trainer',
    'Evaluate on the validation CSV (MSE / MAE, or accuracy for classification)',
    'Save the model state dict + tokenizer to the Volume and record them as a bionemo_weights row (ft_id)',
  ],
  provide: [
    'Train and evaluation CSVs in a UC Volume, each with a sequence column and a target column',
    'ESM variant, task type, steps, micro-batch size, precision',
    'MLP head: dropout, hidden size, target size, learning rate and LR multiplier',
    'Use LoRA is recorded on the run but not applied: the encoder is always frozen',
  ],
  get: [
    'Fine-tuned weights in the Volume + a bionemo_weights row (ft_id) for inference',
    'MLflow run with validation metrics (val_mse / val_mae, or val_accuracy)',
  ],
  models: [
    { name: 'ESM-2 (650M / 3B)', kind: 'in-process', purpose: 'frozen protein language-model encoder', io: 'sequence → mean-pooled embedding' },
    { name: 'MLP head', kind: 'in-process', purpose: 'the only trained part; learns your target', io: 'embedding → regression value or class' },
  ],
  runtime: [
    'Long-running serverless GPU (A10) notebook job; track progress in Search Past Runs',
    'Plain Hugging Face + Transformer Engine, no NVIDIA container; without a staged TE wheel it runs stock HF ESM-2 (correct, slower)',
    'ESM-2 weights load from a Volume HF cache; pre-stage them if the run cannot download (serverless cannot reach the HF CDN)',
  ],
}

const TASK_TYPES = ['regression', 'classification']
const PRECISIONS = ['bf16-mixed', 'fp16', 'bf16', 'fp32', 'fp32-mixed', '16-mixed', 'fp16-mixed']

// Compact timestamp for default run/experiment labels (matches the other tabs).
function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

export function BionemoFinetuneTab() {
  const variants = useQuery({ queryKey: ['bionemo', 'variants'], queryFn: api.bionemoVariants })
  const esm2 = variants.data?.esm2 ?? []
  const defaults = useQuery({ queryKey: ['bionemo', 'defaults'], queryFn: api.bionemoDefaults })

  // User's explicit choice (empty until they pick/type); effective values fall
  // back to the loaded defaults — derived, not stored, so we never setState
  // during render/effect. Train/eval default to the BLAT_ECOLX sample data.
  const [esmVariantSel, setEsmVariant] = useState('')
  const esmVariant = esmVariantSel || esm2[0] || ''
  const [trainDataSel, setTrainData] = useState('')
  const trainData = trainDataSel || defaults.data?.train_data || ''
  const [evalDataSel, setEvalData] = useState('')
  const evalData = evalDataSel || defaults.data?.evaluation_data || ''
  const [useLora, setUseLora] = useState(false)
  const [label, setLabel] = useState(`esm2_finetune_${ts()}`)
  const [experiment, setExperiment] = useState('gwb_bionemo_esm2_finetune')
  const [taskType, setTaskType] = useState('regression')
  const [numSteps, setNumSteps] = useState(50)
  const [microBatch, setMicroBatch] = useState(2)
  const [precision, setPrecision] = useState('bf16-mixed')
  const [dropout, setDropout] = useState(0.25)
  const [hiddenSize, setHiddenSize] = useState(256)
  const [targetSize, setTargetSize] = useState(1)
  const [lr, setLr] = useState(5e-3)
  const [lrMult, setLrMult] = useState(1e2)

  const start = useMutation({
    mutationFn: () =>
      api.bionemoFinetune({
        esm_variant: esmVariant,
        train_data: trainData,
        evaluation_data: evalData,
        finetune_label: label,
        experiment_name: experiment,
        should_use_lora: useLora,
        task_type: taskType,
        num_steps: numSteps,
        micro_batch_size: microBatch,
        precision,
        mlp_ft_dropout: dropout,
        mlp_hidden_size: hiddenSize,
        mlp_target_size: targetSize,
        mlp_lr: lr,
        mlp_lr_multiplier: lrMult,
      }),
  })

  const csvOk = (p: string) => p.trim().startsWith('/Volumes') && p.trim().endsWith('.csv')
  const canStart =
    !!esmVariant && csvOk(trainData) && csvOk(evalData) && !!label.trim() && !!experiment.trim()

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Fine-tune ESM-2 on Labeled Sequences</h3>
        <InfoPopover title="ESM-2 Fine-tune" info={FINETUNE_INFO} />
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {/* Column 1 — data + identity */}
        <Section title="Data & run">
          <Field label="ESM variant">
            <Select value={esmVariant} onChange={setEsmVariant} options={esm2} />
          </Field>
          <Field label="Train data (UC Volume *.csv)" error={trainData && !csvOk(trainData) ? 'Must be /Volumes/…/*.csv' : ''}>
            <Text value={trainData} onChange={setTrainData} placeholder="/Volumes/cat/schema/vol/train.csv" />
          </Field>
          <Field label="Evaluation data (UC Volume *.csv)" error={evalData && !csvOk(evalData) ? 'Must be /Volumes/…/*.csv' : ''}>
            <Text value={evalData} onChange={setEvalData} placeholder="/Volumes/cat/schema/vol/eval.csv" />
          </Field>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={useLora} onChange={(e) => setUseLora(e.target.checked)} />
            Use LoRA
          </label>
          <Field label="Fine-tuning label">
            <Text value={label} onChange={setLabel} placeholder="my-stability-ft" />
          </Field>
          <Field label="MLflow experiment name">
            <Text value={experiment} onChange={setExperiment} placeholder="esm2_stability" />
          </Field>
        </Section>

        {/* Column 2 — core hyperparams */}
        <Section title="Training">
          <Field label="Task type">
            <Select value={taskType} onChange={setTaskType} options={TASK_TYPES} />
          </Field>
          <Field label="Number of steps">
            <Num value={numSteps} onChange={setNumSteps} />
          </Field>
          <Field label="Micro batch size">
            <Num value={microBatch} onChange={setMicroBatch} />
          </Field>
          <Field label="Precision">
            <Select value={precision} onChange={setPrecision} options={PRECISIONS} />
          </Field>
        </Section>

        {/* Column 3 — advanced */}
        <Section title="Advanced">
          <Field label="Dropout"><Num value={dropout} onChange={setDropout} step="any" /></Field>
          <Field label="Hidden size"><Num value={hiddenSize} onChange={setHiddenSize} /></Field>
          <Field label="Target size"><Num value={targetSize} onChange={setTargetSize} /></Field>
          <Field label="Learning rate"><Num value={lr} onChange={setLr} step="any" /></Field>
          <Field label="LR multiplier"><Num value={lrMult} onChange={setLrMult} step="any" /></Field>
        </Section>
      </div>

      <button
        onClick={() => start.mutate()}
        disabled={!canStart || start.isPending}
        className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
      >
        {start.isPending ? 'Launching…' : 'Start fine-tuning run'}
      </button>

      {start.data && (
        <div className="rounded-md border border-success/40 bg-success/10 p-3 text-xs">
          <span className="text-success">✓ Fine-tuning run started.</span> Run ID{' '}
          <code className="rounded bg-muted px-1">{start.data.job_run_id}</code>{' '}
          {start.data.run_url && (
            <a href={start.data.run_url} target="_blank" rel="noreferrer" className="text-primary hover:underline">
              View in Databricks ↗
            </a>
          )}
        </div>
      )}
      {start.error && (
        <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          {String(start.error)}
        </div>
      )}

      <div className="border-t border-border pt-4">
        <h3 className="mb-2 text-sm font-semibold">Search past runs</h3>
        <RunSearchSection
          searchKey={['bionemo', 'finetune', 'search'] as const}
          searchFn={api.bionemoFinetuneSearch}
          detailLabel="Variant"
          initialText="esm2"
          viewableStatuses={['complete']}
          renderDialog={(run) => <FinetuneResultBody run={run} />}
        />
      </div>
    </div>
  )
}

// Result dialog body: fine-tune run metrics + weights (result) location.
function FinetuneResultBody({ run }: { run: DBRunRow }) {
  const details = useQuery({
    queryKey: ['bionemo', 'finetune', 'details', run.run_id],
    queryFn: () => api.bionemoFinetuneRunDetails(run.run_id),
  })
  if (details.isLoading) return <p className="text-sm text-muted-foreground">Loading…</p>
  if (details.error) return <p className="text-sm text-destructive">{String(details.error)}</p>
  const d = details.data
  if (!d) return null
  const metrics = Object.entries(d.metrics)
  return (
    <div className="space-y-4 text-sm">
      <div>
        <div className="text-xs font-medium text-muted-foreground">Weights (result) location</div>
        <code className="break-all text-xs">{d.result_location || '—'}</code>
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-muted-foreground">Metrics</div>
        {metrics.length === 0 ? (
          <p className="text-xs text-muted-foreground">No metrics logged.</p>
        ) : (
          <div className="max-h-72 overflow-auto rounded-md border border-border">
            <table className="w-full text-xs">
              <thead className="bg-muted/50 uppercase text-muted-foreground">
                <tr>
                  <th className="px-3 py-1 text-left">Metric</th>
                  <th className="px-3 py-1 text-right">Value</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map(([k, v]) => (
                  <tr key={k} className="border-t border-border">
                    <td className="px-3 py-1">{k}</td>
                    <td className="px-3 py-1 text-right font-mono">
                      {typeof v === 'number' ? v.toFixed(4) : String(v)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}

// ── small shared form controls ───────────────────────────────────────────────
function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <fieldset className="space-y-3 rounded-md border border-border bg-card p-4">
      <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        {title}
      </legend>
      {children}
    </fieldset>
  )
}
function Field({ label, error, children }: { label: string; error?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="mb-1 text-xs font-medium text-foreground">{label}</div>
      {children}
      {error && <div className="mt-1 text-[10px] text-destructive">{error}</div>}
    </label>
  )
}
function Text({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder?: string }) {
  return (
    <input
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      className="w-full rounded-md border border-border bg-background px-2 py-1 text-sm"
    />
  )
}
function Num({ value, onChange, step }: { value: number; onChange: (v: number) => void; step?: string }) {
  return (
    <input
      type="number"
      step={step}
      value={value}
      onChange={(e) => onChange(e.target.value === '' ? 0 : Number(e.target.value))}
      className="w-full rounded-md border border-border bg-background px-2 py-1 text-sm"
    />
  )
}
function Select({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="w-full rounded-md border border-border bg-background px-2 py-1 text-sm"
    >
      {options.map((o) => (
        <option key={o} value={o}>{o}</option>
      ))}
    </select>
  )
}

export { Section, Field, Text, Num, Select }
