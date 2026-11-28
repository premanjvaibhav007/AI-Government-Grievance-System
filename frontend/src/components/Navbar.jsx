import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { authService } from '../services/api';
import { ShieldAlert, LogOut, User as UserIcon, PlusCircle, LayoutDashboard } from 'lucide-react';

export default function Navbar() {
  const navigate = useNavigate();
  const user = authService.getCurrentUser();

  const handleLogout = () => {
    authService.logout();
    navigate('/login');
  };

  return (
    <header className="bg-slate-900 border-b border-slate-800 text-white sticky top-0 z-50 shadow-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center space-x-3">
          <div className="p-2 bg-blue-600 rounded-lg shadow-sm">
            <ShieldAlert className="w-5 h-5 text-white" />
          </div>
          <div>
            <span className="font-bold text-lg tracking-tight bg-gradient-to-r from-white to-slate-300 bg-clip-text text-transparent">
              CivicGrievance AI
            </span>
            <span className="hidden sm:inline-block ml-2 text-xs font-semibold px-2 py-0.5 bg-blue-900/60 text-blue-300 border border-blue-700/50 rounded-full">
              Research Prototype
            </span>
          </div>
        </Link>

        <nav className="flex items-center space-x-3 sm:space-x-4">
          {user ? (
            <>
              {user.role === 'ROLE_ADMIN' || user.role === 'ROLE_OFFICER' ? (
                <Link
                  to="/admin"
                  className="flex items-center space-x-1.5 px-3 py-1.5 text-sm font-medium text-slate-200 hover:text-white hover:bg-slate-800 rounded-md transition"
                >
                  <LayoutDashboard className="w-4 h-4 text-blue-400" />
                  <span>Admin Triage</span>
                </Link>
              ) : null}

              <Link
                to="/dashboard"
                className="flex items-center space-x-1.5 px-3 py-1.5 text-sm font-medium text-slate-200 hover:text-white hover:bg-slate-800 rounded-md transition"
              >
                <span>My Grievances</span>
              </Link>

              <Link
                to="/submit"
                className="flex items-center space-x-1.5 px-3.5 py-1.5 text-sm font-medium bg-blue-600 hover:bg-blue-500 text-white rounded-md transition shadow-sm"
              >
                <PlusCircle className="w-4 h-4" />
                <span>Lodge Grievance</span>
              </Link>

              <div className="h-5 w-px bg-slate-700" />

              <div className="flex items-center space-x-2 text-xs text-slate-400">
                <UserIcon className="w-4 h-4 text-slate-300" />
                <span className="hidden md:inline font-medium text-slate-200">{user.name}</span>
              </div>

              <button
                onClick={handleLogout}
                title="Sign Out"
                className="p-1.5 text-slate-400 hover:text-red-400 hover:bg-slate-800 rounded-md transition"
              >
                <LogOut className="w-4 h-4" />
              </button>
            </>
          ) : (
            <>
              <Link
                to="/login"
                className="text-sm font-medium text-slate-300 hover:text-white px-3 py-1.5 rounded-md hover:bg-slate-800 transition"
              >
                Sign In
              </Link>
              <Link
                to="/register"
                className="text-sm font-medium bg-blue-600 hover:bg-blue-500 text-white px-3.5 py-1.5 rounded-md transition shadow-sm"
              >
                Register Citizen
              </Link>
            </>
          )}
        </nav>
      </div>
    </header>
  );
}

