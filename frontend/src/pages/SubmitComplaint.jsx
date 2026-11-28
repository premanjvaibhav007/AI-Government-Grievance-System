import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { complaintService } from '../services/api';
import PriorityBadge from '../components/PriorityBadge';
import { Send, Sparkles, CheckCircle2, AlertTriangle, ShieldCheck } from 'lucide-react';

export default function SubmitComplaint() {
  const navigate = useNavigate();
  const [complaintText, setComplaintText] = useState('');
  const [location, setLocation] = useState('Manhattan');
  const [language, setLanguage] = useState('en');
  const [preview, setPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [submitLoading, setSubmitLoading] = useState(false);
  const [error, setError] = useState('');

  const handleAiPreview = async () => {
    if (!complaintText.trim()) return;
    setPreviewLoading(true);
    setError('');
    try {
      const data = await complaintService.previewAiTriage(complaintText, location, language);
      setPreview(data);
    } catch (err) {
      console.warn("AI Triage preview failed:", err);
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!complaintText.trim()) return;
    setSubmitLoading(true);
    setError('');
    try {
      const result = await complaintService.submitComplaint({
        complaintText,
        location,
        language
      });
      navigate(`/complaints/${result.id}`);
    } catch (err) {
      setError(err.response?.data?.detail || err.response?.data?.message || 'Submission failed. Please check backend connection.');
    } finally {
      setSubmitLoading(false);
    }
  };

  const sampleTexts = [
    {
      label: "Water Leak Hazard (English)",
      text: "Burst high-pressure water pipe flooding apartment basement and exposed electric wires.",
      loc: "Manhattan",
      lang: "en"
    },
    {
      label: "Dangerous Wire (Bangla)",
      text: "রাস্তার বৈদ্যুতিক তার ছিঁড়ে পড়ে আছে, যে কোনো মুহূর্তে বড় দুর্ঘটনা ঘটতে পারে।",
      loc: "Dhaka",
      lang: "bn"
    },
    {
      label: "Routine Illegal Parking",
      text: "Commercial van parked across residential driveway blocking exit.",
      loc: "Queens",
      lang: "en"
    }
  ];

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">Lodge a Public Grievance</h1>
        <p className="text-sm text-slate-500 mt-1">
          Our AI system analyzes your grievance in real-time using NLI urgency prediction and multi-factor priority triage.
        </p>
      </div>

      {error && (
        <div className="mb-6 p-4 bg-red-50 border border-red-200 text-red-700 rounded-xl text-sm flex items-center gap-2">
          <AlertTriangle className="w-5 h-5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Preset Quick Samples */}
      <div className="mb-6 p-3.5 bg-blue-50/60 border border-blue-100 rounded-xl">
        <span className="text-xs font-semibold text-blue-900 uppercase tracking-wider block mb-2">
          Try Research Sample Grievances:
        </span>
        <div className="flex flex-wrap gap-2">
          {sampleTexts.map((s, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => {
                setComplaintText(s.text);
                setLocation(s.loc);
                setLanguage(s.lang);
                setPreview(null);
              }}
              className="px-2.5 py-1.5 bg-white hover:bg-blue-100/70 border border-blue-200 text-blue-800 text-xs rounded-lg font-medium transition shadow-2xs"
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Form Column */}
        <form onSubmit={handleSubmit} className="lg:col-span-2 space-y-5 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
          <div>
            <label className="block text-xs font-semibold text-slate-700 uppercase tracking-wider mb-1.5">
              Complaint Description / Grievance Narrative
            </label>
            <textarea
              rows={5}
              required
              value={complaintText}
              onChange={(e) => setComplaintText(e.target.value)}
              placeholder="Describe the problem, hazards, specific street address, or severity..."
              className="w-full p-3.5 bg-slate-50 border border-slate-200 rounded-xl text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 uppercase tracking-wider mb-1">
                Zone / Borough
              </label>
              <select
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                className="w-full py-2.5 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
              >
                <optgroup label="NYC Boroughs">
                  <option value="Manhattan">Manhattan (High Density)</option>
                  <option value="Brooklyn">Brooklyn (Medium Density)</option>
                  <option value="Queens">Queens (Medium Density)</option>
                  <option value="Bronx">Bronx (Medium Density)</option>
                  <option value="Staten Island">Staten Island (Suburban)</option>
                </optgroup>
                <optgroup label="Bangladesh Urban Hubs">
                  <option value="Dhaka">Dhaka (High Density)</option>
                  <option value="Chittagong">Chittagong</option>
                  <option value="Sylhet">Sylhet</option>
                  <option value="Khulna">Khulna</option>
                </optgroup>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 uppercase tracking-wider mb-1">
                Grievance Language
              </label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full py-2.5 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
              >
                <option value="en">English (NYC 311 Model Pipeline)</option>
                <option value="bn">Bangla (BanglaPSG Multilingual NLI Pipeline)</option>
              </select>
            </div>
          </div>

          <div className="flex flex-col sm:flex-row items-center gap-3 pt-2">
            <button
              type="button"
              onClick={handleAiPreview}
              disabled={previewLoading || !complaintText.trim()}
              className="w-full sm:w-auto px-4 py-2.5 bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold text-xs rounded-lg transition flex items-center justify-center gap-2 border border-slate-200 disabled:opacity-50"
            >
              <Sparkles className="w-4 h-4 text-blue-600" />
              <span>{previewLoading ? 'Analyzing NLP...' : 'Test AI Triage Preview'}</span>
            </button>

            <button
              type="submit"
              disabled={submitLoading || !complaintText.trim()}
              className="w-full sm:flex-1 py-2.5 px-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold text-sm rounded-lg shadow-sm hover:shadow transition flex items-center justify-center gap-2 disabled:opacity-50"
            >
              <Send className="w-4 h-4" />
              <span>{submitLoading ? 'Registering Grievance...' : 'Submit Grievance to City'}</span>
            </button>
          </div>
        </form>

        {/* AI Preview Column */}
        <div className="space-y-4">
          <div className="bg-white p-5 rounded-2xl border border-slate-200 shadow-sm">
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5 pb-3 border-b border-slate-100">
              <ShieldCheck className="w-4 h-4 text-blue-600" />
              <span>AI Triage Preview</span>
            </h3>

            {preview ? (
              <div className="mt-4 space-y-4 text-xs">
                <div>
                  <span className="text-slate-400 block mb-0.5">Predicted Category</span>
                  <div className="flex items-center justify-between">
                    <strong className="text-slate-900 text-sm">{preview.category.predicted_category}</strong>
                    <span className="text-slate-500 font-medium">
                      {(preview.category.confidence * 100).toFixed(1)}% conf
                    </span>
                  </div>
                </div>

                <div>
                  <span className="text-slate-400 block mb-0.5">NLI Urgency Prediction</span>
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-900">{preview.urgency.predicted_urgency} Urgency</span>
                    <span className="text-slate-500">{(preview.urgency.confidence * 100).toFixed(1)}%</span>
                  </div>
                  {preview.urgency.selected_hypothesis && (
                    <p className="mt-1 text-[11px] text-slate-500 italic bg-slate-50 p-2 rounded border border-slate-100">
                      "{preview.urgency.selected_hypothesis}"
                    </p>
                  )}
                </div>

                <div className="pt-2 border-t border-slate-100">
                  <span className="text-slate-400 block mb-1">Composite Priority Level</span>
                  <div className="flex items-center gap-2">
                    <PriorityBadge priority={preview.priority.priority_level} size="lg" />
                    <span className="text-slate-500 font-mono text-xs">
                      (Score: {preview.priority.priority_score})
                    </span>
                  </div>
                  <p className="mt-1.5 text-slate-600 font-medium">
                    {preview.priority.handling_guidance || preview.priority.sla?.handling_guidance}
                  </p>
                </div>

                {(preview.priority.needs_human_review || preview.priority.governance?.needs_human_review) && (
                  <div className="p-2 bg-amber-50 border border-amber-200 rounded text-amber-800 text-[11px]">
                    Requires administrative review due to safety policy threshold.
                  </div>
                )}
              </div>
            ) : (
              <div className="py-12 text-center text-slate-400 text-xs">
                Enter your grievance and click <strong>Test AI Triage Preview</strong> to inspect category inference and zero-shot NLI entailment scores.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

