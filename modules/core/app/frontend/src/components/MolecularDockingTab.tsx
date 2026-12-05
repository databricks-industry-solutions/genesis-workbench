import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'

import { api } from '@/api/client'
import { ClipboardPaste } from '@/components/ClipboardPaste'
import { DataTable } from '@/components/DataTable'
import { DruglikenessPanel, MetricsStrip } from '@/components/DockingMetrics'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import { MolstarViewer } from '@/components/MolstarViewer'
import { RealtimeProgress } from '@/components/RealtimeProgress'
import { useSseMutation } from '@/hooks/useSseMutation'
import type { DockingPose, MolecularDockingResponse } from '@/types/api'
import { StructurePicker } from '@/components/StructurePicker'
import { cn } from '@/lib/utils'

// Reviewed against routers/small_molecule.py (diffdock/stream) + services/molecular_docking.py.
// Interactive SSE; two DiffDock serving endpoints called in sequence, the rest computed in-process.
const DOCKING_INFO: ScreenInfo = {
  whatItDoes:
    'Predicts 3D binding poses of a small molecule (SMILES) inside a target protein with DiffDock, ranked by DiffDock confidence.',
  howItWorks: [
    'Compute ESM-2 embeddings of the target protein — DiffDock ESM Embeddings endpoint',
    'Generate and rank N poses with DiffDock, reusing those embeddings',
    'Per pose: contacts, binding-site residues, buried ligand area (in-process)',
    'Build Mol* viewers and the ligand druglikeness summary; log to MLflow',
  ],
  provide: [
    'Target protein as PDB (a 6agt chain-A excerpt by default, or pick a structure)',
    'Ligand SMILES',
    'Number of poses (1–20)',
  ],
  get: [
    'Ranked poses with DiffDock confidence, contacts, pocket size, and buried area',
    'Interactive 3D pose viewer (hydrophobicity surface or cartoon + pose) and RDKit druglikeness',
  ],
  models: [
    { name: 'DiffDock ESM Embeddings', kind: 'endpoint', purpose: 'ESM-2 embedding of the target', io: 'protein PDB → embeddings' },
    { name: 'DiffDock', kind: 'endpoint', purpose: 'generate and score docking poses', io: 'protein PDB + SMILES + embeddings → ranked poses + confidence' },
    { name: 'RDKit druglikeness', kind: 'in-process', purpose: 'physicochemical summary of the ligand', io: 'SMILES → descriptors' },
    { name: 'Contact / SASA metrics', kind: 'in-process', purpose: 'contacts, binding-site residues, buried area per pose', io: 'protein PDB + pose → metrics' },
  ],
  runtime: [
    'Interactive — streams progress in the request (not a batch job); runs logged to MLflow under gwb_molecular_docking by default',
    'DiffDock confidence is a pose-ranking score, not a binding energy — compare poses within a run rather than reading it as affinity',
  ],
}

function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

export function MolecularDockingTab() {
  // Defaults: SMILES + 50-residue PDB excerpt of chain A from 6agt, fetched
  // server-side so the React bundle doesn't carry a multi-KB string.
  const example = useQuery({
    queryKey: ['small_molecule', 'diffdock', 'example'],
    queryFn: api.diffdockExample,
    staleTime: Infinity,
  })

  const [smiles, setSmiles] = useState('')
  const [proteinPdb, setProteinPdb] = useState('')
  const [numSamples, setNumSamples] = useState(5)
  const [experiment, setExperiment] = useState('gwb_molecular_docking')
  const [runName, setRunName] = useState(`molecular_docking_${ts()}`)
  const [selectedRank, setSelectedRank] = useState<number | null>(null)
  const [dockView, setDockView] = useState<'overlay' | 'hydrophobicity'>('hydrophobicity')

  // Seed the form once the example payload loads.
  useEffect(() => {
    if (!example.data) return
    setSmiles((cur) => cur || example.data!.smiles)
    setProteinPdb((cur) => cur || example.data!.pdb)
  }, [example.data])

  const dock = useSseMutation<
    {
      protein_pdb: string
      ligand_smiles: string
      num_samples: number
      mlflow_experiment: string
      mlflow_run_name: string
    },
    MolecularDockingResponse
  >('/api/small_molecule/diffdock/stream')

  // When a new result arrives, jump to the top-ranked pose so the viewer
  // shows something meaningful immediately.
  useEffect(() => {
    if (!dock.data?.poses?.length) {
      setSelectedRank(null)
      return
    }
    const firstOk = dock.data.poses.find((p) => !p.error) ?? dock.data.poses[0]
    setSelectedRank(firstOk.rank)
  }, [dock.data])

  const canRun = Boolean(
    smiles.trim() && proteinPdb.trim() && experiment.trim() && runName.trim() && !dock.isPending,
  )

  const runDocking = () =>
    dock.start({
      protein_pdb: proteinPdb,
      ligand_smiles: smiles,
      num_samples: numSamples,
      mlflow_experiment: experiment,
      mlflow_run_name: runName,
    })

  const selectedPose = useMemo<DockingPose | null>(() => {
    if (!dock.data || selectedRank == null) return null
    return dock.data.poses.find((p) => p.rank === selectedRank) ?? null
  }, [dock.data, selectedRank])

  const tableColumns = useMemo<ColumnDef<DockingPose, unknown>[]>(
    () => [
      { id: 'rank', header: 'Rank', accessorKey: 'rank' },
      {
        id: 'confidence',
        header: 'Confidence',
        accessorFn: (r) => r.confidence.toFixed(4),
      },
      {
        id: 'status',
        header: 'Status',
        cell: (ctx) =>
          ctx.row.original.error ? (
            <span className="text-destructive">Failed</span>
          ) : (
            <span className="text-success">OK</span>
          ),
      },
    ],
    [],
  )

  const mlflowUrl = dock.data
    ? `${window.location.protocol}//${window.location.host.replace(/-\d+\.aws\.databricksapps\.com$/, '')}/ml/experiments/${dock.data.experiment_id}/runs/${dock.data.run_id}`
    : null

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Simulate Ligand Binding to a Target</h3>
        <InfoPopover title="Molecular Docking" info={DOCKING_INFO} />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(320px,420px)_1fr]">
        {/* Left form */}
        <div className="space-y-3">
          <label className="block text-xs">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="block uppercase tracking-wide text-muted-foreground">
                Ligand (SMILES)
              </span>
              <ClipboardPaste kind="molecule" label="Paste molecule" onPick={(it) => setSmiles(it.value)} />
            </div>
            <input
              value={smiles}
              onChange={(e) => setSmiles(e.target.value)}
              placeholder="CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"
              className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
            />
          </label>

          <label className="block text-xs">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="block uppercase tracking-wide text-muted-foreground">
                Target protein (PDB)
              </span>
              <StructurePicker onPick={setProteinPdb} />
            </div>
            <textarea
              rows={10}
              value={proteinPdb}
              onChange={(e) => setProteinPdb(e.target.value)}
              placeholder="ATOM…  — or use “Pick a structure from a prior run”"
              className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-[10px] leading-tight"
            />
          </label>

          <label className="block text-xs">
            <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
              Number of poses
            </span>
            <input
              type="range"
              min={1}
              max={20}
              step={1}
              value={numSamples}
              onChange={(e) => setNumSamples(parseInt(e.target.value))}
              className="w-full"
            />
            <div className="mt-1 text-muted-foreground">{numSamples}</div>
          </label>

          <div className="rounded-md border border-border bg-card p-3 text-xs">
            <div className="mb-2 font-medium uppercase tracking-wide text-muted-foreground">
              MLflow tracking
            </div>
            <label className="block">
              <span className="mb-1 block text-muted-foreground">Experiment</span>
              <input
                value={experiment}
                onChange={(e) => setExperiment(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
              />
            </label>
            <label className="mt-2 block">
              <span className="mb-1 block text-muted-foreground">Run name</span>
              <input
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
              />
            </label>
          </div>

          <div className="flex gap-2">
            <button
              onClick={runDocking}
              disabled={!canRun}
              className="flex-1 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
            >
              {dock.isPending ? 'Docking…' : 'Run docking'}
            </button>
            <button
              onClick={() => dock.reset()}
              disabled={!dock.data && !dock.error}
              className="rounded-md border border-border px-4 py-2 text-sm hover:bg-accent disabled:opacity-50"
            >
              Clear
            </button>
          </div>
        </div>

        {/* Right viewer + results */}
        <div className="space-y-3">
          {dock.isPending && (
            <RealtimeProgress
              title={`Generating ${numSamples} pose${numSamples > 1 ? 's' : ''}`}
              pct={dock.progress?.pct ?? 0}
              msg={dock.progress?.msg ?? 'Starting…'}
              stages={[
                { label: 'Computing ESM-2 embeddings', pctEnd: 25 },
                { label: 'Running DiffDock pose generation', pctEnd: 85 },
                { label: 'Building viewers + logging', pctEnd: 100 },
              ]}
            />
          )}

          {dock.error && (
            <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
              {String(dock.error)}
            </div>
          )}

          {dock.data && dock.data.poses.length === 0 && (
            <div className="rounded-md border border-border bg-muted/30 p-4 text-sm text-muted-foreground">
              DiffDock returned no poses.
            </div>
          )}

          {dock.data && dock.data.poses.length > 0 && (
            <>
              <div className="flex flex-wrap items-end gap-3">
                <label className="block text-xs">
                  <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
                    Pose
                  </span>
                  <select
                    value={selectedRank ?? ''}
                    onChange={(e) => setSelectedRank(parseInt(e.target.value))}
                    className="rounded-md border border-border bg-background px-3 py-2 text-sm"
                  >
                    {dock.data.poses.map((p) => (
                      <option key={p.rank} value={p.rank}>
                        Rank {p.rank} — confidence {p.confidence.toFixed(4)}
                        {p.error ? ' (failed)' : ''}
                      </option>
                    ))}
                  </select>
                </label>
                <div className="text-xs text-muted-foreground">
                  {dock.data.n_success}/{dock.data.poses.length} pose
                  {dock.data.poses.length === 1 ? '' : 's'} succeeded
                </div>
                {mlflowUrl && (
                  <a
                    href={mlflowUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="ml-auto text-xs text-primary hover:underline"
                  >
                    View MLflow run ↗
                  </a>
                )}
              </div>

              {selectedPose?.error ? (
                <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
                  Pose generation reported an error: {selectedPose.error}
                </div>
              ) : null}

              {selectedPose?.viewer_html_hydrophobicity ? (
                <div className="mb-2 flex flex-wrap items-center gap-1">
                  <span className="mr-1 text-xs uppercase tracking-wide text-muted-foreground">View</span>
                  {(
                    [
                      ['hydrophobicity', 'Hydrophobicity surface'],
                      ['overlay', 'Cartoon + pose'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setDockView(id)}
                      className={cn(
                        'rounded-md border px-3 py-2 text-xs transition-colors',
                        dockView === id
                          ? 'border-primary bg-primary/10 text-primary'
                          : 'border-border text-muted-foreground hover:bg-accent',
                      )}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              ) : null}

              <MolstarViewer
                viewerHtml={
                  (dockView === 'hydrophobicity'
                    ? (selectedPose?.viewer_html_hydrophobicity ?? selectedPose?.viewer_html)
                    : selectedPose?.viewer_html) ?? null
                }
                height={520}
              />

              {selectedPose && !selectedPose.error && (
                <MetricsStrip
                  items={[
                    { label: 'Dock conf.', value: selectedPose.confidence != null ? selectedPose.confidence.toFixed(3) : '', title: 'DiffDock pose confidence' },
                    { label: 'Contacts', value: selectedPose.contact_count != null ? String(selectedPose.contact_count) : '', title: 'Heavy-atom target–ligand contacts within 4 Å' },
                    { label: 'Site residues', value: selectedPose.n_site_residues != null ? String(selectedPose.n_site_residues) : '', title: 'Binding-site residues within 5 Å of the ligand' },
                    { label: 'Buried area', value: selectedPose.buried_area != null ? `${selectedPose.buried_area} Å²` : '', title: 'Ligand SASA buried in this pose (higher = more enclosed)' },
                  ]}
                />
              )}

              <DruglikenessPanel dl={dock.data.ligand_druglikeness} />

              <details className="rounded-md border border-border">
                <summary className="cursor-pointer px-4 py-2 text-sm">
                  All docking results
                </summary>
                <div className="p-3">
                  <DataTable columns={tableColumns} data={dock.data.poses} />
                </div>
              </details>
            </>
          )}

          {!dock.isPending && !dock.data && !dock.error && (
            <div className="rounded-md border border-border bg-muted/30 p-4 text-sm text-muted-foreground">
              Submit the form to dock the selected ligand against the target protein.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
