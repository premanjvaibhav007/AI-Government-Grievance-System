import React, { useState, useEffect } from 'react';
import { adminService } from '../services/api';
import PriorityBadge from '../components/PriorityBadge';
import StatusBadge from '../components/StatusBadge';
import {
  ShieldAlert,
  Search,
  Filter,
  CheckCircle,
  AlertTriangle,
  RotateCcw,
  Building,
  UserCheck,
  FileSpreadsheet
} from 'lucide-react';

export default function AdminDashboard() {
  const [complaints, setComplaints] = useState([]);
  const [stats, setStats] = useState(null);
  const [departments, setDepartments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedPriority, setSelectedPriority] = useState('ALL');
  const [selectedStatus, setSelectedStatus] = useState('ALL');

  // Override Modal State
  const [overrideModalOpen, setOverrideModalOpen] = useState(false);
  const [targetComplaint, setTargetComplaint] = useState(null);
  const [overridePriority, setOverridePriority] = useState('P1');
  const [overrideStatus, setOverrideStatus] = useState('ASSIGNED');
  const [overrideDept, setOverrideDept] = useState('');
  const [overrideRemarks, setOverrideRemarks] = useState('');
  const [actionLoading, setActionLoading] = useState(false);

  useEffect(() => {
    loadDashboardData();
  }, [selectedPriority, selectedStatus]);

  const loadDashboardData = async () => {
    setLoading(true);
    try {
      const p = selectedPriority === 'ALL' ? null : selectedPriority;
      const s = selectedStatus === 'ALL' ? null : selectedStatus;
      const [listData, statsData, deptsData] = await Promise.all([
        adminService.getAllComplaints(p, s),
        adminService.getDashboardStats(),
        adminService.getDepartments()
      ]);
      setComplaints(listData);
      setStats(statsData);
      setDepartments(deptsData);
    } catch (err) {
      console.error('Failed to load admin data:', err);
    } finally {
      setLoading(false);
    }
  };

  const openOverrideModal = (complaint) => {
    setTargetComplaint(complaint);
    setOverridePriority(complaint.priority);
    setOverrideStatus(complaint.status);
    setOverrideRemarks('');
    setOverrideModalOpen(true);
  };

  const handleSaveOverride = async (e) => {
    e.preventDefault();
    if (!targetComplaint) return;
    setActionLoading(true);
    try {
      await adminService.overridePriority(targetComplaint.id, {
        newPriority: overridePriority,
        newStatus: overrideStatus,
        departmentId: overrideDept ? parseInt(overrideDept) : null,
        remarks: overrideRemarks || 'Administrative review completed by triage officer.'
      });
      setOverrideModalOpen(false);
      loadDashboardData();
    } catch (err) {
      alert('Override failed: ' + (err.response?.data?.detail || err.response?.data?.message || err.message));
    } finally {
      setActionLoading(false);
    }
  };

  const filtered = complaints.filter((c) => {
    return (
      c.id.toString().includes(searchTerm) ||
      c.complaintText.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.category.toLowerCase().includes(searchTerm.toLowerCase())
    );
  });

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <ShieldAlert className="w-6 h-6 text-blue-600" />
            <span>Administrative Grievance Triage & SLA Dashboard</span>
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Real-time multi-factor prioritization, zero-shot NLI severity triage, and human officer overrides.
          </p>
        </div>
      </div>

      {/* KPI Stats Cards */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-1">
              Total Grievances
            </span>
            <span className="text-3xl font-extrabold text-slate-900">{stats.total_complaints || 0}</span>
          </div>

          <div className="bg-white p-5 rounded-xl border border-red-200 shadow-2xs bg-red-50/20">
            <span className="text-xs font-semibold text-red-600 uppercase tracking-wider block mb-1">
              P1 Emergency Dispatch
            </span>
            <span className="text-3xl font-extrabold text-red-700">
              {complaints.filter((c) => c.priority === 'P1').length}
            </span>
          </div>

          <div className="bg-white p-5 rounded-xl border border-amber-200 shadow-2xs bg-amber-50/20">
            <span className="text-xs font-semibold text-amber-600 uppercase tracking-wider block mb-1">
              P2 Expedited Routing
            </span>
            <span className="text-3xl font-extrabold text-amber-700">
              {complaints.filter((c) => c.priority === 'P2').length}
            </span>
          </div>

          <div className="bg-white p-5 rounded-xl border border-emerald-200 shadow-2xs bg-emerald-50/20">
            <span className="text-xs font-semibold text-emerald-600 uppercase tracking-wider block mb-1">
              Resolved Cases
            </span>
            <span className="text-3xl font-extrabold text-emerald-700">
              {complaints.filter((c) => c.status === 'RESOLVED').length}
            </span>
          </div>
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-2xs grid grid-cols-1 sm:grid-cols-4 gap-3">
        <div className="sm:col-span-2 relative">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Search by Complaint ID (#), keyword, or agency..."
            className="w-full pl-9 pr-4 py-2 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
          />
        </div>

        <div>
          <select
            value={selectedPriority}
            onChange={(e) => setSelectedPriority(e.target.value)}
            className="w-full py-2 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
          >
            <option value="ALL">Filter: All Priorities</option>
            <option value="P1">P1 - Immediate Review</option>
            <option value="P2">P2 - Expedited Routing</option>
            <option value="P3">P3 - Routine Queue</option>
          </select>
        </div>

        <div>
          <select
            value={selectedStatus}
            onChange={(e) => setSelectedStatus(e.target.value)}
            className="w-full py-2 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition"
          >
            <option value="ALL">Filter: All Statuses</option>
            <option value="SUBMITTED">Submitted</option>
            <option value="UNDER_REVIEW">Under Review</option>
            <option value="ASSIGNED">Assigned</option>
            <option value="IN_PROGRESS">In Progress</option>
            <option value="RESOLVED">Resolved</option>
          </select>
        </div>
      </div>

      {/* Complaints Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 font-semibold text-slate-600 uppercase tracking-wider">
              <tr>
                <th className="px-4 py-3.5">ID</th>
                <th className="px-4 py-3.5">Citizen & Grievance</th>
                <th className="px-4 py-3.5">Category (Conf)</th>
                <th className="px-4 py-3.5">Urgency (NLI)</th>
                <th className="px-4 py-3.5">Priority & SLA</th>
                <th className="px-4 py-3.5">Assigned Agency</th>
                <th className="px-4 py-3.5">Status</th>
                <th className="px-4 py-3.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {loading ? (
                <tr>
                  <td colSpan={8} className="text-center py-12 text-slate-400">
                    Loading records from database...
                  </td>
                </tr>
              ) : filtered.length === 0 ? (
                <tr>
                  <td colSpan={8} className="text-center py-12 text-slate-400">
                    No complaints found matching this filter criteria.
                  </td>
                </tr>
              ) : (
                filtered.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-50/70 transition">
                    <td className="px-4 py-3 font-mono font-bold text-slate-500">#{c.id}</td>
                    <td className="px-4 py-3 max-w-xs">
                      <span className="font-semibold text-slate-900 block truncate">{c.citizenName}</span>
                      <p className="text-slate-500 line-clamp-1 mt-0.5">{c.complaintText}</p>
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <span className="font-semibold text-slate-800">{c.category}</span>
                      <span className="text-[11px] text-slate-400 block">{(c.confidence * 100).toFixed(0)}% confidence</span>
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <span className="font-medium text-slate-700">{c.urgency}</span>
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <PriorityBadge priority={c.priority} />
                      <span className="text-[11px] text-slate-400 block mt-0.5">{c.targetSlaHours || 48}h target</span>
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap text-slate-700 font-medium">
                      {c.departmentName}
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <StatusBadge status={c.status} />
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap text-right space-x-1">
                      <button
                        onClick={() => openOverrideModal(c)}
                        className="px-2.5 py-1 text-xs font-semibold bg-blue-50 text-blue-700 hover:bg-blue-100 rounded-md transition"
                      >
                        Review / Override
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Override Modal */}
      {overrideModalOpen && targetComplaint && (
        <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-lg w-full p-6 shadow-2xl border border-slate-200 space-y-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div>
                <h3 className="font-bold text-base text-slate-900">
                  Administrative Override & Triage Review
                </h3>
                <span className="text-xs text-slate-400 font-mono">Complaint #{targetComplaint.id}</span>
              </div>
              <button
                onClick={() => setOverrideModalOpen(false)}
                className="text-slate-400 hover:text-slate-600 text-lg leading-none"
              >
                &times;
              </button>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg text-xs space-y-1 border border-slate-100">
              <span className="text-slate-400 block uppercase font-semibold">Grievance Excerpt:</span>
              <p className="text-slate-800 line-clamp-3">{targetComplaint.complaintText}</p>
            </div>

            <form onSubmit={handleSaveOverride} className="space-y-4 text-xs">
              <div>
                <label className="block font-semibold text-slate-700 uppercase tracking-wider mb-1">
                  Adjust Priority Level
                </label>
                <select
                  value={overridePriority}
                  onChange={(e) => setOverridePriority(e.target.value)}
                  className="w-full py-2 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="P1">P1 - Immediate Review (Emergency)</option>
                  <option value="P2">P2 - Expedited Review (Operational)</option>
                  <option value="P3">P3 - Routine Queue (Standard)</option>
                </select>
              </div>

              <div>
                <label className="block font-semibold text-slate-700 uppercase tracking-wider mb-1">
                  Update Resolution Status
                </label>
                <select
                  value={overrideStatus}
                  onChange={(e) => setOverrideStatus(e.target.value)}
                  className="w-full py-2 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="UNDER_REVIEW">Under Review</option>
                  <option value="ASSIGNED">Assigned to Department</option>
                  <option value="IN_PROGRESS">In Progress</option>
                  <option value="RESOLVED">Resolved</option>
                  <option value="REJECTED">Rejected</option>
                </select>
              </div>

              <div>
                <label className="block font-semibold text-slate-700 uppercase tracking-wider mb-1">
                  Reassign Agency / Department
                </label>
                <select
                  value={overrideDept}
                  onChange={(e) => setOverrideDept(e.target.value)}
                  className="w-full py-2 px-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="">Keep Current ({targetComplaint.departmentName})</option>
                  {departments.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.departmentName}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block font-semibold text-slate-700 uppercase tracking-wider mb-1">
                  Officer Justification Remarks (Mandatory for Audit Trail)
                </label>
                <textarea
                  rows={3}
                  required
                  value={overrideRemarks}
                  onChange={(e) => setOverrideRemarks(e.target.value)}
                  placeholder="State operational rationale, inspection verification findings, or legal justification..."
                  className="w-full p-2.5 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div className="flex justify-end gap-2 pt-3 border-t border-slate-100">
                <button
                  type="button"
                  onClick={() => setOverrideModalOpen(false)}
                  className="px-4 py-2 border border-slate-200 rounded-lg text-slate-600 hover:bg-slate-50 font-semibold"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={actionLoading}
                  className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg font-semibold shadow-sm"
                >
                  {actionLoading ? 'Saving Audit Record...' : 'Apply Official Override'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

