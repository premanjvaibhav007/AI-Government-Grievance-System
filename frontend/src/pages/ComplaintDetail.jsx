import React, { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { complaintService } from '../services/api';
import PriorityBadge from '../components/PriorityBadge';
import StatusBadge from '../components/StatusBadge';
import { ShieldAlert, ArrowLeft, Clock, MapPin, Building, CheckCircle, BrainCircuit } from 'lucide-react';

export default function ComplaintDetail() {
  const { id } = useParams();
  const [complaint, setComplaint] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadDetails();
  }, [id]);

  const loadDetails = async () => {
    try {
      const data = await complaintService.getComplaintById(id);
      setComplaint(data);
    } catch (err) {
      console.error('Failed to load complaint details:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="text-center py-20 text-slate-400 text-sm">Loading grievance audit file...</div>;
  }

  if (!complaint) {
    return (
      <div className="max-w-3xl mx-auto py-16 text-center">
        <h2 className="text-lg font-bold text-slate-800">Grievance not found</h2>
        <Link to="/dashboard" className="text-blue-600 text-sm font-semibold mt-2 inline-block">
          Return to dashboard
        </Link>
      </div>
    );
  }

  let nliScoresObj = {};
  try {
    if (complaint.nliScores) {
      nliScoresObj = typeof complaint.nliScores === 'string' ? JSON.parse(complaint.nliScores) : complaint.nliScores;
    }
  } catch (e) {
    nliScoresObj = {};
  }

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      <div className="flex items-center justify-between">
        <Link
          to="/dashboard"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-500 hover:text-slate-800 transition"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Grievances</span>
        </Link>
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400 font-mono">ID: #{complaint.id}</span>
          <StatusBadge status={complaint.status} />
        </div>
      </div>

      {/* Main Grievance Card */}
      <div className="bg-white rounded-2xl p-6 sm:p-8 border border-slate-200 shadow-sm space-y-6">
        <div>
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-1">
            Grievance Description
          </span>
          <h1 className="text-lg sm:text-xl font-bold text-slate-900 leading-relaxed">
            {complaint.complaintText}
          </h1>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-4 border-y border-slate-100 text-xs">
          <div>
            <span className="text-slate-400 block mb-0.5">Location / Zone</span>
            <span className="font-semibold text-slate-800 flex items-center gap-1">
              <MapPin className="w-3.5 h-3.5 text-slate-400" />
              {complaint.location}
            </span>
          </div>
          <div>
            <span className="text-slate-400 block mb-0.5">Assigned Agency</span>
            <span className="font-semibold text-slate-800 flex items-center gap-1">
              <Building className="w-3.5 h-3.5 text-slate-400" />
              {complaint.departmentName}
            </span>
          </div>
          <div>
            <span className="text-slate-400 block mb-0.5">Lodged Date</span>
            <span className="font-semibold text-slate-800 flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-slate-400" />
              {new Date(complaint.createdAt).toLocaleDateString()}
            </span>
          </div>
          <div>
            <span className="text-slate-400 block mb-0.5">Citizen Name</span>
            <span className="font-semibold text-slate-800">{complaint.citizenName}</span>
          </div>
        </div>

        {/* AI Prediction & Inference Audit Box */}
        <div className="bg-slate-50 rounded-xl p-5 border border-slate-200/80 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center gap-2">
              <BrainCircuit className="w-4 h-4 text-blue-600" />
              <span>AI Triage Decision Explanation</span>
            </h3>
            <span className="text-[11px] font-mono text-slate-500 bg-white px-2 py-0.5 rounded border border-slate-200">
              Model v1.0.0
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="bg-white p-3.5 rounded-lg border border-slate-200 shadow-2xs">
              <span className="text-slate-400 block mb-1">1. Category Prediction</span>
              <strong className="text-slate-900 text-sm block mb-1">{complaint.category}</strong>
              <div className="text-slate-500">
                Confidence: <strong className="text-slate-700">{(complaint.confidence * 100).toFixed(1)}%</strong>
              </div>
            </div>

            <div className="bg-white p-3.5 rounded-lg border border-slate-200 shadow-2xs">
              <span className="text-slate-400 block mb-1">2. Zero-Shot NLI Urgency</span>
              <strong className="text-slate-900 text-sm block mb-1">{complaint.urgency} Urgency</strong>
              <div className="space-y-1 mt-2">
                {Object.entries(nliScoresObj).map(([key, val]) => (
                  <div key={key} className="flex justify-between text-[11px]">
                    <span className="text-slate-500">{key}:</span>
                    <span className="font-mono text-slate-700">{(val * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-white p-3.5 rounded-lg border border-slate-200 shadow-2xs">
              <span className="text-slate-400 block mb-1">3. Composite Priority Score</span>
              <div className="flex items-center gap-2 mb-1">
                <PriorityBadge priority={complaint.priority} size="lg" />
                <span className="font-mono text-slate-700 font-bold text-sm">
                  ({complaint.priorityScore || 2.0})
                </span>
              </div>
              <span className="text-[11px] text-slate-500 block mt-1">
                SLA: {complaint.targetSlaHours || 48}h target resolution
              </span>
            </div>
          </div>

          <div className="text-[11px] text-slate-500 pt-2 border-t border-slate-200">
            <strong>Formula Reference:</strong> <code>Priority Score = (0.70 * Urgency) + (0.30 * Density)</code>. 
            Score &gt;= 2.5 =&gt; P1 Immediate, 1.5 - 2.5 =&gt; P2 Expedited, &lt; 1.5 =&gt; P3 Routine.
          </div>
        </div>
      </div>
    </div>
  );
}

