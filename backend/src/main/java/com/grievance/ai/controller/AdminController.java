package com.grievance.ai.controller;

import com.grievance.ai.dto.ComplaintResponseDto;
import com.grievance.ai.dto.OverrideDto;
import com.grievance.ai.model.Complaint;
import com.grievance.ai.model.Department;
import com.grievance.ai.repository.ComplaintRepository;
import com.grievance.ai.repository.DepartmentRepository;
import com.grievance.ai.service.ComplaintService;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/admin")
@RequiredArgsConstructor
@PreAuthorize("hasAnyAuthority('ROLE_ADMIN', 'ROLE_OFFICER')")
@CrossOrigin(origins = "*")
public class AdminController {

    private final ComplaintService complaintService;
    private final ComplaintRepository complaintRepository;
    private final DepartmentRepository departmentRepository;

    @GetMapping("/complaints")
    public ResponseEntity<List<ComplaintResponseDto>> getAllComplaints(
            @RequestParam(required = false) String priority,
            @RequestParam(required = false) String status
    ) {
        if (priority != null) {
            return ResponseEntity.ok(
                    complaintRepository.findByPriorityLevelOrderByCreatedAtDesc(Complaint.PriorityLevel.valueOf(priority.toUpperCase())).stream()
                            .map(complaintService::getComplaintById)
                            .toList()
            );
        }
        if (status != null) {
            return ResponseEntity.ok(
                    complaintRepository.findByStatusOrderByCreatedAtDesc(Complaint.Status.valueOf(status.toUpperCase())).stream()
                            .map(complaintService::getComplaintById)
                            .toList()
            );
        }
        return ResponseEntity.ok(complaintService.getAllComplaints());
    }

    @PostMapping("/complaints/{id}/override")
    public ResponseEntity<ComplaintResponseDto> overrideComplaint(
            @PathVariable Long id,
            @AuthenticationPrincipal UserDetails userDetails,
            @Valid @RequestBody OverrideDto dto
    ) {
        return ResponseEntity.ok(complaintService.applyAdminOverride(id, userDetails.getUsername(), dto));
    }

    @GetMapping("/stats")
    public ResponseEntity<Map<String, Object>> getDashboardStats() {
        Map<String, Object> stats = new HashMap<>();
        stats.put("total_complaints", complaintRepository.count());
        stats.put("by_category", complaintRepository.countByCategory());
        stats.put("by_urgency", complaintRepository.countByUrgency());
        stats.put("by_priority", complaintRepository.countByPriority());
        return ResponseEntity.ok(stats);
    }

    @GetMapping("/departments")
    public ResponseEntity<List<Department>> getDepartments() {
        return ResponseEntity.ok(departmentRepository.findAll());
    }
}

