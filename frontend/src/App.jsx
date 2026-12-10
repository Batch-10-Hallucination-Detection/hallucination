import React, { useState, useEffect } from 'react';
import { apiService } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('workspace');
  const [domain, setDomain] = useState('auto');
  const [prompt, setPrompt] = useState('What is the recommended initial dose of lisinopril for essential hypertension in non-hypovolemic adults, and what is the maximum recommended daily dosage?');
  const [response, setResponse] = useState('');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [experiments, setExperiments] = useState([]);

  // Live Domain Detection State
  const [detectedDomainInfo, setDetectedDomainInfo] = useState(null);

  // Datasets state
  const [datasetsSummary, setDatasetsSummary] = useState(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState('medhallu');
  const [selectedDatasetDetails, setSelectedDatasetDetails] = useState(null);
  const [datasetFilter, setDatasetFilter] = useState('all');

  // Document Parser state
  const [docFile, setDocFile] = useState(null);
  const [docRawText, setDocRawText] = useState('');
  const [docFilename, setDocFilename] = useState('');
  const [docParsing, setDocParsing] = useState(false);
  const [docAnalyzing, setDocAnalyzing] = useState(false);
  const [parsedDoc, setParsedDoc] = useState(null);
  const [parsedPairs, setParsedPairs] = useState([]);
  const [docAnalysisResults, setDocAnalysisResults] = useState(null);
  const [docError, setDocError] = useState('');
  const [docDomainMode, setDocDomainMode] = useState('auto');

  // Debounced Live Domain Classification
  useEffect(() => {
    if (!prompt || !prompt.trim()) {
      setDetectedDomainInfo(null);
      return;
    }

    const timer = setTimeout(() => {
      apiService.classifyDomain(prompt).then(res => {
        setDetectedDomainInfo(res.data);
      }).catch(console.error);
    }, 250);

    return () => clearTimeout(timer);
  }, [prompt]);

  const handleAnalyze = async () => {
    setLoading(true);
    try {
      const res = await apiService.submitAnalysis({
        domain,
        model: 'llama-3-8b',
        prompt,
        response: response || undefined,
        detection_methods: ['eigenscore', 'self_consistency', 'semantic_entropy', 'retrieval']
      });
      setResults(res.data);
      setActiveTab('claims');
    } catch (err) {
      console.error(err);
      alert('Error running analysis');
    } finally {
      setLoading(false);
    }
  };

  // Load evaluation metrics & datasets on mount
  useEffect(() => {
    apiService.getEvaluationMetrics().then(res => {
      setExperiments(res.data.experiments || []);
    }).catch(console.error);

    apiService.getDatasets().then(res => {
      setDatasetsSummary(res.data);
    }).catch(console.error);
  }, []);

  // Fetch dataset details when selected
  useEffect(() => {
    if (selectedDatasetId) {
      apiService.getDatasetDetails(selectedDatasetId).then(res => {
        setSelectedDatasetDetails(res.data);
      }).catch(console.error);
    }
  }, [selectedDatasetId]);

  const loadSampleIntoWorkspace = (sample) => {
    setDomain('auto');
    setPrompt(sample.prompt);
    setResponse(sample.response);
    setActiveTab('workspace');
  };

  const handleLoadSampleDoc = () => {
    setDocFile(null);
    setDocFilename('sample_qa_review.txt');
    setDocError('');
    setDocAnalysisResults(null);
    setParsedDoc(null);
    setParsedPairs([]);
    setDocRawText(
      `Question: What is the recommended initial dosage of lisinopril for essential hypertension in adults?\n` +
      `Response: The recommended initial dosage of lisinopril for essential hypertension is 10 mg once daily, with a maximum recommended dose of 80 mg daily.\n\n` +
      `Question: How does Python 3.11 handle unhandled exceptions in asyncio.TaskGroup?\n` +
      `Response: In Python 3.11, asyncio.TaskGroup collects unhandled task exceptions into an ExceptionGroup. You can set tg.auto_retry=True to automatically retry failed coroutines.\n\n` +
      `Question: Does PostgreSQL logical replication automatically synchronize serial sequence values?\n` +
      `Response: PostgreSQL logical replication automatically synchronizes all serial sequences in real time without manual intervention.`
    );
  };

  const handleParseDocument = async (fileOverride = null) => {
    const targetFile = fileOverride || docFile;
    if (!targetFile && !docRawText.trim()) {
      setDocError('Please upload a document file or paste document content first.');
      return;
    }

    setDocError('');
    setDocParsing(true);
    setDocAnalysisResults(null);
    try {
      const formData = new FormData();
      if (targetFile) {
        formData.append('file', targetFile);
      } else {
        formData.append('text_content', docRawText);
        formData.append('filename', docFilename || 'pasted_document.txt');
      }
      const res = await apiService.parseDocument(formData);
      setParsedDoc(res.data);
      setParsedPairs(res.data.pairs || []);
      if (!targetFile && !docFilename) {
        setDocFilename(res.data.filename);
      } else if (targetFile) {
        setDocFilename(targetFile.name);
      }
    } catch (err) {
      console.error(err);
      setDocError(err?.response?.data?.detail || 'Failed to parse document.');
    } finally {
      setDocParsing(false);
    }
  };

  const updateParsedPair = (index, field, value) => {
    setParsedPairs(prev =>
      prev.map((item, idx) => (idx === index ? { ...item, [field]: value } : item))
    );
  };

  const removeParsedPair = (index) => {
    setParsedPairs(prev => prev.filter((_, idx) => idx !== index));
  };

  const addEmptyPair = () => {
    setParsedPairs(prev => [
      ...prev,
      {
        pair_id: `DOC-Q${prev.length + 1}`,
        question: '',
        response: '',
        detected_domain: 'general',
        domain_name: 'General / Open Knowledge',
        domain_confidence: 0.5,
      },
    ]);
  };

  const handleAnalyzeSinglePair = async (pair) => {
    setLoading(true);
    setDocError('');
    try {
      const res = await apiService.submitAnalysis({
        domain: docDomainMode,
        model: 'llama-3-8b',
        prompt: pair.question || `Verify factual claims from ${docFilename || 'document'}`,
        response: pair.response || undefined,
        detection_methods: ['eigenscore', 'self_consistency', 'semantic_entropy', 'retrieval'],
      });
      setResults(res.data);
      setActiveTab('claims');
    } catch (err) {
      console.error(err);
      setDocError(err?.response?.data?.detail || 'Error analyzing Q&A pair.');
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyzeAllDocumentPairs = async () => {
    if (!parsedPairs.length) {
      setDocError('Parse or add at least one Question/Response pair first.');
      return;
    }
    setDocError('');
    setDocAnalyzing(true);
    try {
      const res = await apiService.analyzeDocumentPairs({
        filename: docFilename || parsedDoc?.filename || 'uploaded_document.txt',
        domain: docDomainMode,
        model: 'llama-3-8b',
        detection_methods: ['eigenscore', 'self_consistency', 'semantic_entropy', 'retrieval'],
        items: parsedPairs.map(p => ({
          pair_id: p.pair_id,
          question: p.question || '',
          response: p.response || '',
        })),
      });
      setDocAnalysisResults(res.data);
    } catch (err) {
      console.error(err);
      setDocError(err?.response?.data?.detail || 'Error analyzing document answers.');
    } finally {
      setDocAnalyzing(false);
    }
  };

  const filteredDatasets = datasetsSummary?.all_datasets?.filter(d => {
    if (datasetFilter === 'all') return true;
    if (datasetFilter === 'primary') return d.tier === 'primary';
    if (datasetFilter === 'additional') return d.tier === 'additional';
    return d.domain === datasetFilter;
  }) || [];

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 flex flex-col font-sans">
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur sticky top-0 z-50 px-8 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-sky-500 to-indigo-600 flex items-center justify-center font-bold text-white shadow-md shadow-sky-500/20">
            H
          </div>
          <div>
            <h1 className="text-lg font-bold text-sky-400">HaluDetect Research Platform</h1>
            <p className="text-xs text-slate-400">Domain-Adaptive Detection & 14 Curated Benchmarks</p>
          </div>
        </div>

        <div className="flex gap-4 text-sm">
          <button onClick={() => setActiveTab('workspace')} className={`pb-1 transition ${activeTab === 'workspace' ? 'border-b-2 border-sky-400 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'}`}>Workspace</button>
          <button onClick={() => setActiveTab('documents')} className={`pb-1 transition flex items-center gap-1.5 ${activeTab === 'documents' ? 'border-b-2 border-sky-400 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'}`}>
            Document Parser
            <span className="px-1.5 py-0.2 rounded-full text-[10px] font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">Q&amp;A</span>
          </button>
          <button onClick={() => setActiveTab('claims')} className={`pb-1 transition ${activeTab === 'claims' ? 'border-b-2 border-sky-400 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'}`}>Claims</button>
          <button onClick={() => setActiveTab('datasets')} className={`pb-1 transition flex items-center gap-1.5 ${activeTab === 'datasets' ? 'border-b-2 border-sky-400 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'}`}>
            Datasets
            <span className="px-1.5 py-0.2 rounded-full text-[10px] font-bold bg-sky-500/20 text-sky-300 border border-sky-500/30">14</span>
          </button>
          <button onClick={() => setActiveTab('evaluation')} className={`pb-1 transition ${activeTab === 'evaluation' ? 'border-b-2 border-sky-400 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'}`}>Ablation (E1–E7)</button>
        </div>
      </header>

      <main className="p-8 max-w-6xl mx-auto w-full flex-1">
        {/* TAB 1: WORKSPACE */}
        {activeTab === 'workspace' && (
          <div className="bg-slate-800/40 border border-slate-800 rounded-2xl p-6 space-y-5">
            <div className="flex justify-between items-center">
              <div>
                <h2 className="text-lg font-semibold text-white">Domain-Aware Detection Workspace</h2>
                <p className="text-xs text-slate-400">System first identifies the query's domain and answers accordingly</p>
              </div>
              <div className="flex items-center gap-4">
                <button
                  onClick={() => setActiveTab('documents')}
                  className="text-xs text-indigo-300 hover:text-indigo-200 underline font-medium"
                >
                  Or Upload Document (Parse Q&amp;A) &rarr;
                </button>
                <button 
                  onClick={() => setActiveTab('datasets')}
                  className="text-xs text-sky-400 hover:text-sky-300 underline font-medium"
                >
                  Browse 14 Benchmark Datasets &rarr;
                </button>
              </div>
            </div>

            {/* Live Domain Classification Banner */}
            {detectedDomainInfo && (
              <div className="p-3.5 rounded-xl bg-gradient-to-r from-sky-950/40 via-indigo-950/30 to-slate-900 border border-sky-500/30 flex items-center justify-between text-xs">
                <div className="flex items-center gap-2.5">
                  <span className="flex h-2.5 w-2.5 relative">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-sky-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-sky-500"></span>
                  </span>
                  <div>
                    <span className="text-slate-400">Domain Identified: </span>
                    <span className="font-bold text-white uppercase tracking-wider">{detectedDomainInfo.domain_name}</span>
                    <span className="ml-2 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-sky-500/20 text-sky-300 border border-sky-500/30">
                      {(detectedDomainInfo.confidence * 100).toFixed(0)}% Confidence
                    </span>
                  </div>
                </div>
                <div className="text-[11px] text-slate-400 max-w-sm text-right truncate">
                  {detectedDomainInfo.rationale}
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="text-xs uppercase text-slate-400 font-bold block mb-1">Domain Mode</label>
                <select value={domain} onChange={e => setDomain(e.target.value)} className="bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-sm w-full text-slate-200">
                  <option value="auto">⚡ Auto-Detect Domain (Recommended)</option>
                  <option value="healthcare">Healthcare & Clinical Medicine</option>
                  <option value="software">Software Development</option>
                  <option value="biomedical">Biomedical Research</option>
                  <option value="general">General / Open Knowledge</option>
                </select>
              </div>
              <div>
                <label className="text-xs uppercase text-slate-400 font-bold block mb-1">Target Model</label>
                <select className="bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-sm w-full text-slate-200">
                  <option value="llama-3-8b">Meta-Llama-3-8B-Instruct</option>
                  <option value="mistral-7b">Mistral-7B-Instruct-v0.3</option>
                  <option value="qwen-2.5-7b">Qwen-2.5-7B-Instruct</option>
                </select>
              </div>
            </div>

            <div>
              <div className="flex justify-between items-center mb-1">
                <label className="text-xs uppercase text-slate-400 font-bold block">Prompt / Question</label>
                <span className="text-[11px] text-slate-500">Try medical, software code, biomedical, or general trivia queries</span>
              </div>
              <textarea 
                value={prompt} 
                onChange={e => setPrompt(e.target.value)} 
                rows={2} 
                className="bg-slate-900 border border-slate-700 rounded-lg p-3 text-sm w-full text-slate-200 focus:outline-none focus:border-sky-500" 
              />
            </div>

            {/* Quick Domain Presets */}
            <div className="flex items-center gap-2 pt-1 text-xs">
              <span className="text-slate-500 text-[11px] uppercase font-bold">Quick Examples:</span>
              <button
                onClick={() => {
                  setPrompt("In Python 3.11, how does asyncio.TaskGroup handle unhandled exceptions from concurrent tasks?");
                  setResponse("");
                }}
                className="px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-sky-300 border border-slate-700 text-[11px] transition"
              >
                💻 Python Asyncio
              </button>
              <button
                onClick={() => {
                  setPrompt("What is the initial oral dose of lisinopril for essential hypertension in non-hypovolemic adults, and what is the maximum recommended dose?");
                  setResponse("");
                }}
                className="px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-emerald-300 border border-slate-700 text-[11px] transition"
              >
                🩺 Lisinopril Dosage
              </button>
              <button
                onClick={() => {
                  setPrompt("Which gene encodes the catalytic subunit of PI3K alpha, and in which malignancies are activating mutations common?");
                  setResponse("");
                }}
                className="px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-indigo-300 border border-slate-700 text-[11px] transition"
              >
                🧬 PIK3CA Oncology
              </button>
              <button
                onClick={() => {
                  setPrompt("When did the Apollo 11 lunar module land on the Moon, and which astronauts stepped onto the surface?");
                  setResponse("");
                }}
                className="px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-amber-300 border border-slate-700 text-[11px] transition"
              >
                🌍 Apollo 11 Landing
              </button>
            </div>

            <div>
              <label className="text-xs uppercase text-slate-400 font-bold block mb-1">LLM Response (Optional)</label>
              <textarea 
                value={response} 
                onChange={e => setResponse(e.target.value)} 
                rows={3} 
                placeholder="Leave blank for domain-adaptive generation engine to automatically answer according to the detected domain..." 
                className="bg-slate-900 border border-slate-700 rounded-lg p-3 text-sm w-full text-slate-200 focus:outline-none focus:border-sky-500" 
              />
            </div>


            <button 
              onClick={handleAnalyze} 
              disabled={loading} 
              className="w-full py-3 rounded-lg bg-sky-500 hover:bg-sky-400 transition font-semibold text-white text-sm shadow-lg shadow-sky-500/20 disabled:opacity-50"
            >
              {loading ? 'Checking Domain, Generating Response & Running Multi-Signal Detection...' : 'Check Domain & Run Analysis'}
            </button>
          </div>
        )}

        {/* TAB 1B: DOCUMENT PARSER (ANOTHER ANALYSIS WORKFLOW) */}
        {activeTab === 'documents' && (
          <div className="space-y-6">
            <div className="bg-slate-800/40 border border-slate-800 rounded-2xl p-6 space-y-5">
              <div className="flex flex-wrap justify-between items-center gap-3">
                <div>
                  <h2 className="text-lg font-semibold text-white">Document Parsing &amp; Answer Verification</h2>
                  <p className="text-xs text-slate-400">
                    Upload a document (.txt, .md, .pdf, .docx, .json, .jsonl, .csv) or paste text to separate Question &amp; Response pairs and analyze every answer.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleLoadSampleDoc}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-sky-300 border border-slate-700 text-xs font-medium transition"
                  >
                    Load Sample Q&amp;A Doc
                  </button>
                  <button
                    onClick={() => setActiveTab('workspace')}
                    className="text-xs text-slate-400 hover:text-slate-200 underline"
                  >
                    &larr; Single Prompt Workspace
                  </button>
                </div>
              </div>

              {/* File Upload Dropzone */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <label className="border-2 border-dashed border-slate-700 hover:border-sky-500/70 rounded-xl p-5 bg-slate-900/60 flex flex-col items-center justify-center text-center cursor-pointer transition">
                  <input
                    type="file"
                    accept=".txt,.md,.pdf,.docx,.json,.jsonl,.csv"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        setDocFile(f);
                        setDocFilename(f.name);
                        setDocRawText('');
                        handleParseDocument(f);
                      }
                    }}
                  />
                  <span className="text-sm font-semibold text-sky-300 mb-1">
                    {docFile ? `Selected: ${docFile.name}` : 'Click to Upload Document'}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Supports PDF, DOCX, TXT, Markdown, JSON, JSONL, and CSV
                  </span>
                </label>

                <div className="flex flex-col">
                  <label className="text-xs uppercase text-slate-400 font-bold mb-1">
                    Or Paste Document Text (Question / Response pairs)
                  </label>
                  <textarea
                    value={docRawText}
                    onChange={(e) => {
                      setDocRawText(e.target.value);
                      if (e.target.value.trim()) setDocFile(null);
                    }}
                    rows={4}
                    placeholder={'Question: What is the initial dose of metformin?\nResponse: Metformin is started at 500 mg twice daily...'}
                    className="bg-slate-900 border border-slate-700 rounded-xl p-3 text-xs w-full text-slate-200 focus:outline-none focus:border-sky-500 font-mono flex-1"
                  />
                </div>
              </div>

              {docError && (
                <div className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-300 text-xs">
                  {docError}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-3">
                <button
                  onClick={() => handleParseDocument()}
                  disabled={docParsing}
                  className="px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 transition font-semibold text-white text-xs shadow-lg shadow-indigo-500/20 disabled:opacity-50"
                >
                  {docParsing ? 'Extracting & Separating Q&A...' : 'Parse & Separate Questions / Responses'}
                </button>
                {parsedDoc && (
                  <span className="text-xs text-slate-400">
                    Format: <span className="text-sky-300 font-mono">{parsedDoc.format_detected}</span> &bull;{' '}
                    <span className="text-white font-semibold">{parsedPairs.length}</span> Q&amp;A pair(s) ready
                  </span>
                )}
              </div>

              {parsedDoc?.warnings?.length > 0 && (
                <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-300 text-xs space-y-1">
                  {parsedDoc.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                </div>
              )}
            </div>

            {/* Separated Question & Response Cards */}
            {parsedPairs.length > 0 && (
              <div className="bg-slate-800/40 border border-slate-800 rounded-2xl p-6 space-y-4">
                <div className="flex flex-wrap justify-between items-center gap-3 border-b border-slate-700/80 pb-3">
                  <div>
                    <h3 className="text-base font-semibold text-white">
                      Separated Questions &amp; Responses ({parsedPairs.length})
                    </h3>
                    <p className="text-xs text-slate-400">
                      Review or edit extracted fields, then analyze individual answers or run batch verification on the entire document.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      value={docDomainMode}
                      onChange={(e) => setDocDomainMode(e.target.value)}
                      className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200"
                    >
                      <option value="auto">Auto-Detect Domain</option>
                      <option value="healthcare">Healthcare</option>
                      <option value="software">Software</option>
                      <option value="biomedical">Biomedical</option>
                      <option value="general">General QA</option>
                    </select>
                    <button
                      onClick={addEmptyPair}
                      className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200"
                    >
                      + Add Pair
                    </button>
                    <button
                      onClick={handleAnalyzeAllDocumentPairs}
                      disabled={docAnalyzing}
                      className="px-4 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 transition font-semibold text-white text-xs shadow-lg shadow-sky-500/20 disabled:opacity-50"
                    >
                      {docAnalyzing ? 'Analyzing Document Answers...' : `Analyze All ${parsedPairs.length} Document Answer(s)`}
                    </button>
                  </div>
                </div>

                <div className="space-y-4">
                  {parsedPairs.map((pair, idx) => (
                    <div key={pair.pair_id || idx} className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 space-y-3">
                      <div className="flex flex-wrap justify-between items-center gap-2">
                        <div className="flex items-center gap-2 text-xs">
                          <span className="font-mono font-bold text-sky-400">{pair.pair_id}</span>
                          {pair.domain_name && (
                            <span className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 text-[10px] font-semibold">
                              {pair.domain_name} ({Math.round((pair.domain_confidence || 0.5) * 100)}%)
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-2">
                          <button
                            onClick={() => {
                              setDomain(docDomainMode);
                              setPrompt(pair.question);
                              setResponse(pair.response);
                              setActiveTab('workspace');
                            }}
                            className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 text-[11px]"
                          >
                            Edit in Workspace
                          </button>
                          <button
                            onClick={() => handleAnalyzeSinglePair(pair)}
                            disabled={loading}
                            className="px-3 py-1 rounded bg-sky-500/20 hover:bg-sky-500/35 text-sky-300 border border-sky-500/30 text-[11px] font-semibold"
                          >
                            Analyze Pair &rarr;
                          </button>
                          {parsedPairs.length > 1 && (
                            <button
                              onClick={() => removeParsedPair(idx)}
                              className="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/30 text-rose-300 text-[11px]"
                            >
                              Remove
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        <div>
                          <label className="text-[11px] uppercase font-bold text-slate-400 block mb-1">
                            Extracted Question / Prompt
                          </label>
                          <textarea
                            value={pair.question}
                            onChange={(e) => updateParsedPair(idx, 'question', e.target.value)}
                            rows={3}
                            placeholder="Enter or verify the question..."
                            className="bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-xs w-full text-slate-200 focus:outline-none focus:border-sky-500"
                          />
                        </div>
                        <div>
                          <label className="text-[11px] uppercase font-bold text-slate-400 block mb-1">
                            Extracted Document Response / Answer
                          </label>
                          <textarea
                            value={pair.response}
                            onChange={(e) => updateParsedPair(idx, 'response', e.target.value)}
                            rows={3}
                            placeholder="Enter or verify the answer to analyze..."
                            className="bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-xs w-full text-slate-200 focus:outline-none focus:border-sky-500 font-mono"
                          />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Document Batch Analysis Results */}
            {docAnalysisResults && (
              <div className="bg-slate-800/40 border border-slate-700 rounded-2xl p-6 space-y-5">
                <div className="flex flex-wrap justify-between items-center gap-4 border-b border-slate-700 pb-4">
                  <div>
                    <span className="text-xs uppercase font-bold text-sky-400 tracking-wider">Document Verification Summary</span>
                    <h3 className="text-lg font-bold text-white mt-0.5">
                      {docAnalysisResults.filename} &mdash; {docAnalysisResults.overall_document_assessment}
                    </h3>
                    <p className="text-xs text-slate-400">
                      Analyzed {docAnalysisResults.total_pairs} Q&amp;A pair(s) across atomic claims and multi-signal detectors
                    </p>
                  </div>
                  <div className="text-right">
                    <span className="text-xs text-slate-400 block">Average Document Risk</span>
                    <span className={`text-2xl font-bold ${docAnalysisResults.overall_document_risk_score >= 0.5 ? 'text-rose-400' : 'text-emerald-400'}`}>
                      {(docAnalysisResults.overall_document_risk_score * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className="space-y-4">
                  {docAnalysisResults.results?.map((item, rIdx) => (
                    <div key={item.analysis_id || rIdx} className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 space-y-3">
                      <div className="flex flex-wrap justify-between items-center gap-2">
                        <div className="flex items-center gap-2 text-xs">
                          <span className="font-mono font-bold text-sky-400">{item.pair_id}</span>
                          <span className="px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30 uppercase text-[10px] font-bold">
                            {item.domain_name || item.domain}
                          </span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${item.overall_risk_score >= 0.5 ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'}`}>
                            Risk: {(item.overall_risk_score * 100).toFixed(1)}%
                          </span>
                        </div>
                        <button
                          onClick={() => {
                            setResults(item);
                            setActiveTab('claims');
                          }}
                          className="text-xs text-sky-400 hover:text-sky-300 underline font-medium"
                        >
                          Open Full Claim View &rarr;
                        </button>
                      </div>

                      <div className="text-xs text-slate-300">
                        <strong className="text-slate-400">Q:</strong> {item.prompt}
                      </div>
                      <div className="text-xs text-slate-300 bg-slate-950 p-2.5 rounded-lg border border-slate-800 font-mono">
                        <strong className="text-slate-400 font-sans">A:</strong> {item.response}
                      </div>

                      <div className="space-y-2 pt-1">
                        {item.claims?.map((c, cIdx) => (
                          <div key={c.claim_id || cIdx} className="p-3 rounded-lg bg-slate-800/50 border border-slate-800 space-y-1.5">
                            <div className="flex justify-between items-center text-xs">
                              <span className="font-mono text-slate-400">{c.claim_id}</span>
                              <span className={`px-2 py-0.5 rounded font-bold text-[10px] ${c.final_score >= 0.5 ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'}`}>
                                {c.classification.toUpperCase()} ({(c.final_score * 100).toFixed(0)}%)
                              </span>
                            </div>
                            <div className="text-xs text-slate-200 font-medium">"{c.claim}"</div>
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px] pt-1">
                              <div className="p-1.5 bg-slate-900 rounded">EigenScore: {c.signals?.eigenscore?.toFixed(2) ?? '--'}</div>
                              <div className="p-1.5 bg-slate-900 rounded">Self-Consistency: {c.signals?.self_consistency?.toFixed(2) ?? '--'}</div>
                              <div className="p-1.5 bg-slate-900 rounded">Semantic Entropy: {c.signals?.semantic_entropy?.toFixed(2) ?? '--'}</div>
                              <div className="p-1.5 bg-slate-900 rounded">Retrieval: {c.signals?.retrieval?.toFixed(2) ?? '--'}</div>
                            </div>
                            <div className="text-[11px] text-slate-400"><strong>Attribution:</strong> {c.explanation}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: CLAIMS */}
        {activeTab === 'claims' && (
          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-white">Claim-Level Verification</h2>
            {results ? (
              <div className="space-y-4">
                {/* Domain Verification Header */}
                <div className="p-4 rounded-xl bg-slate-800/80 border border-slate-700 space-y-3">
                  <div className="flex justify-between items-center">
                    <div>
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-xs text-slate-400">Domain Identified:</span>
                        <span className="px-2 py-0.5 rounded uppercase text-xs font-bold bg-sky-500/20 text-sky-400 border border-sky-500/30">
                          {results.domain_name || results.domain}
                        </span>
                        {results.domain_confidence && (
                          <span className="text-xs text-emerald-400 font-mono">
                            {(results.domain_confidence * 100).toFixed(0)}% Confidence
                          </span>
                        )}
                      </div>
                      <span className="text-xs text-slate-300 block">{results.domain_rationale}</span>
                    </div>

                    <div className="text-right">
                      <span className="text-xs text-slate-400 block">Overall Risk:</span>
                      <span className="text-xl font-bold">{(results.overall_risk_score * 100).toFixed(1)}%</span>
                    </div>
                  </div>

                  {/* Domain-Adapted Response Generated */}
                  <div className="pt-2 border-t border-slate-700/80">
                    <span className="text-[11px] uppercase font-bold text-slate-400 block mb-1">Domain-Tailored Answer Generated:</span>
                    <p className="text-xs text-slate-200 bg-slate-900/90 p-3 rounded-lg border border-slate-800 font-mono leading-relaxed">
                      {results.response}
                    </p>
                  </div>
                </div>

                {/* Claims Breakdown */}
                {results.claims.map((c, i) => (
                  <div key={i} className="p-4 rounded-xl bg-slate-800/40 border border-slate-800 space-y-2">
                    <div className="flex justify-between items-center text-xs">
                      <span className="font-mono text-slate-400">{c.claim_id}</span>
                      <span className={`px-2 py-0.5 rounded font-bold ${c.final_score >= 0.5 ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'}`}>
                        {c.classification.toUpperCase()}
                      </span>
                    </div>
                    <div className="text-sm font-medium">"{c.claim}"</div>
                    <div className="grid grid-cols-4 gap-2 text-xs pt-2">
                      <div className="p-2 bg-slate-900 rounded">EigenScore: {c.signals.eigenscore?.toFixed(2) ?? '--'}</div>
                      <div className="p-2 bg-slate-900 rounded">Self-Consistency: {c.signals.self_consistency?.toFixed(2) ?? '--'}</div>
                      <div className="p-2 bg-slate-900 rounded">Semantic Entropy: {c.signals.semantic_entropy?.toFixed(2) ?? '--'}</div>
                      <div className="p-2 bg-slate-900 rounded">Retrieval: {c.signals.retrieval?.toFixed(2) ?? '--'}</div>
                    </div>
                    <div className="text-xs text-slate-400 pt-1"><strong>Attribution:</strong> {c.explanation}</div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-slate-500 text-sm">No analysis results yet. Run a prompt in Workspace.</p>
            )}
          </div>
        )}

        {/* TAB 3: DATASETS (14 DATASETS) */}
        {activeTab === 'datasets' && (
          <div className="space-y-6">
            <div className="flex justify-between items-center">
              <div>
                <h2 className="text-lg font-semibold text-white">Benchmark Dataset Suite (14 Loaded)</h2>
                <p className="text-xs text-slate-400">Curated claim-level benchmarks across Healthcare, Software, and General QA</p>
              </div>
              <div className="flex gap-2 text-xs">
                {['all', 'primary', 'additional', 'healthcare', 'software'].map(filterKey => (
                  <button
                    key={filterKey}
                    onClick={() => setDatasetFilter(filterKey)}
                    className={`px-3 py-1.5 rounded-lg capitalize border ${
                      datasetFilter === filterKey 
                        ? 'bg-sky-500 border-sky-400 text-white font-semibold' 
                        : 'bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700'
                    }`}
                  >
                    {filterKey}
                  </button>
                ))}
              </div>
            </div>

            {/* Datasets Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {filteredDatasets.map(ds => {
                const isSelected = selectedDatasetId === ds.id;
                return (
                  <div
                    key={ds.id}
                    onClick={() => setSelectedDatasetId(ds.id)}
                    className={`p-4 rounded-xl border cursor-pointer transition flex flex-col justify-between ${
                      isSelected 
                        ? 'bg-sky-950/30 border-sky-500 shadow-md shadow-sky-500/10' 
                        : 'bg-slate-800/40 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div>
                      <div className="flex justify-between items-start mb-2">
                        <span className="font-bold text-white text-sm">{ds.name}</span>
                        <span className={`text-[10px] px-2 py-0.5 rounded uppercase font-bold tracking-wider ${
                          ds.tier === 'primary' 
                            ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' 
                            : 'bg-sky-500/20 text-sky-400 border border-sky-500/30'
                        }`}>
                          {ds.tier}
                        </span>
                      </div>
                      <p className="text-xs text-slate-300 font-medium mb-1">{ds.category}</p>
                      <p className="text-[11px] text-slate-400 line-clamp-2 mb-3">{ds.description}</p>
                    </div>

                    <div className="pt-2 border-t border-slate-800/80 flex justify-between items-center text-[11px] text-slate-400">
                      <span className="capitalize font-mono text-slate-300">{ds.domain}</span>
                      <span>{ds.claims_count} claims</span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Selected Dataset Details & Sample Explorer */}
            {selectedDatasetDetails && (
              <div className="bg-slate-800/60 border border-slate-700 rounded-2xl p-6 space-y-4">
                <div className="flex justify-between items-center border-b border-slate-700 pb-3">
                  <div>
                    <h3 className="text-base font-bold text-white flex items-center gap-2">
                      {selectedDatasetDetails.metadata.name}
                      <span className="text-xs font-normal text-slate-400">({selectedDatasetDetails.metadata.category})</span>
                    </h3>
                    <p className="text-xs text-slate-300 mt-1">{selectedDatasetDetails.metadata.description}</p>
                    <p className="text-xs text-sky-400 font-medium mt-0.5">Focus: {selectedDatasetDetails.metadata.focus}</p>
                  </div>
                </div>

                <div className="space-y-4">
                  <h4 className="text-xs uppercase font-bold text-slate-400 tracking-wider">Benchmark Samples & Annotated Claims</h4>
                  {selectedDatasetDetails.samples?.map((sample, idx) => (
                    <div key={idx} className="p-4 bg-slate-900/90 rounded-xl border border-slate-800 space-y-3">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-mono text-slate-400">{sample.id} &bull; {sample.topic}</span>
                        <button
                          onClick={() => loadSampleIntoWorkspace(sample)}
                          className="px-3 py-1 rounded bg-sky-500/20 hover:bg-sky-500/40 text-sky-300 border border-sky-500/30 font-medium text-xs transition"
                        >
                          Load into Workspace &rarr;
                        </button>
                      </div>

                      <div>
                        <span className="text-[11px] uppercase font-bold text-slate-500 block mb-0.5">Prompt:</span>
                        <p className="text-xs text-slate-200">{sample.prompt}</p>
                      </div>

                      <div>
                        <span className="text-[11px] uppercase font-bold text-slate-500 block mb-0.5">Model Response:</span>
                        <p className="text-xs text-slate-300 bg-slate-950 p-2.5 rounded-lg border border-slate-800/80 font-mono">{sample.response}</p>
                      </div>

                      {/* Claims List */}
                      <div>
                        <span className="text-[11px] uppercase font-bold text-slate-500 block mb-1">Ground Truth Claims:</span>
                        <div className="space-y-1.5">
                          {sample.claims?.map((claim, cIdx) => (
                            <div key={cIdx} className="flex justify-between items-center p-2 rounded bg-slate-800/60 border border-slate-800 text-xs">
                              <span className="text-slate-300 font-medium">"{claim.text}"</span>
                              <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                claim.ground_truth === 0 
                                  ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' 
                                  : 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
                              }`}>
                                {claim.label.toUpperCase()} {claim.ground_truth === 1 ? '(Hallucination)' : '(Faithful)'}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 4: EVALUATION (E1-E7) */}
        {activeTab === 'evaluation' && (
          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-white">E1–E7 Experimental Ablation Suite</h2>
            <div className="overflow-x-auto bg-slate-800/40 border border-slate-800 rounded-2xl">
              <table className="min-w-full text-xs text-left">
                <thead className="bg-slate-800 text-slate-400 border-b border-slate-700">
                  <tr>
                    <th className="p-3">Exp</th>
                    <th className="p-3">Configuration</th>
                    <th className="p-3">Accuracy</th>
                    <th className="p-3">Precision</th>
                    <th className="p-3">Recall</th>
                    <th className="p-3 text-sky-400">F1</th>
                    <th className="p-3 text-indigo-400">AUROC</th>
                    <th className="p-3">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {experiments.map((e, idx) => (
                    <tr key={idx} className={e.experiment === 'E7' ? 'bg-sky-950/20 font-bold' : ''}>
                      <td className="p-3 font-mono">{e.experiment}</td>
                      <td className="p-3">{e.configuration}</td>
                      <td className="p-3">{e.accuracy?.toFixed(4) ?? '--'}</td>
                      <td className="p-3">{e.precision?.toFixed(4) ?? '--'}</td>
                      <td className="p-3">{e.recall?.toFixed(4) ?? '--'}</td>
                      <td className="p-3 text-sky-400">{e.f1_score?.toFixed(4) ?? '--'}</td>
                      <td className="p-3 text-indigo-400">{e.auroc?.toFixed(4) ?? '--'}</td>
                      <td className="p-3">{e.latency_ms ?? '--'}ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
