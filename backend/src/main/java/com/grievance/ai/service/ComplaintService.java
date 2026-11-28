package com.grievance.ai.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.grievance.ai.dto.ComplaintResponseDto;
import com.grievance.ai.dto.ComplaintSubmissionDto;
import com.grievance.ai.dto.OverrideDto;
import com.grievance.ai.dto.PythonAiResponse;
import com.grievance.ai.model.*;
import com.grievance.ai.repository.*;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
@Slf4j
public class ComplaintService {

    private final ComplaintRepository complaintRepository;
    private final UserRepository userRepository;
    private final DepartmentRepository departmentRepository;
    private final ComplaintPredictionRepository predictionRepository;
    private final ComplaintStatusHistoryRepository historyRepository;
    private final AiPredictionClient aiClient;
    private final ObjectMapper objectMapper;

    @Transactional
    public ComplaintResponseDto submitComplaint(Long userId, ComplaintSubmissionDto dto) {
        User user = userRepository.findById(userId)
                .orElseThrow(() -> new IllegalArgumentException("User not found with id: " + userId));

        // 1. Call Python AI Engine
        PythonAiResponse aiRes = aiClient.getAiPredictions(
                dto.getComplaintText(),
                dto.getLocation(),
                dto.getLanguage()
        );

        // 2. Map Category to Department
        String predictedCat = aiRes.getCategory().getPredicted_category();
        Department matchedDept = matchDepartment(predictedCat);

        // 3. Persist Complaint
        Complaint complaint = Complaint.builder()
                .user(user)
                .department(matchedDept)
                .complaintText(dto.getComplaintText())
                .location(dto.getLocation() != null ? dto.getLocation() : "Unspecified")
                .complaintCategory(predictedCat)
                .urgencyLevel(Complaint.UrgencyLevel.valueOf(aiRes.getUrgency().getPredicted_urgency()))
                .priorityLevel(Complaint.PriorityLevel.valueOf(aiRes.getPriority().getPriority_level()))
                .categoryConfidence(BigDecimal.valueOf(aiRes.getCategory().getConfidence()))
                .status(Complaint.Status.SUBMITTED)
                .build();

        Complaint savedComplaint = complaintRepository.save(complaint);

        // 4. Persist AI Audit Record
        String nliJson = "{}";
        try {
            if (aiRes.getUrgency().getEntailment_scores() != null) {
                nliJson = objectMapper.writeValueAsString(aiRes.getUrgency().getEntailment_scores());
            }
        } catch (Exception e) {
            log.warn("Failed to serialize NLI scores: {}", e.getMessage());
        }

        ComplaintPrediction predRecord = ComplaintPrediction.builder()
                .complaint(savedComplaint)
                .predictedCategory(predictedCat)
                .categoryConfidence(BigDecimal.valueOf(aiRes.getCategory().getConfidence()))
                .predictedUrgency(aiRes.getUrgency().getPredicted_urgency())
                .nliScores(nliJson)
                .priorityScore(BigDecimal.valueOf(aiRes.getPriority().getPriority_score()))
                .modelVersion(aiRes.getModel_version())
                .build();

        predictionRepository.save(predRecord);

        // 5. Initial History Log
        ComplaintStatusHistory history = ComplaintStatusHistory.builder()
                .complaint(savedComplaint)
                .previousStatus(null)
                .newStatus(Complaint.Status.SUBMITTED.name())
                .changedBy("System AI Intake")
                .remarks("Complaint intake categorized as '" + predictedCat + "' with priority " + aiRes.getPriority().getPriority_level())
                .isOverride(false)
                .build();

        historyRepository.save(history);

        return mapToDto(savedComplaint, predRecord, aiRes.getPriority());
    }

    public List<ComplaintResponseDto> getUserComplaints(Long userId) {
        return complaintRepository.findByUserIdOrderByCreatedAtDesc(userId).stream()
                .map(this::mapComplaintToDto)
                .collect(Collectors.toList());
    }

    public List<ComplaintResponseDto> getAllComplaints() {
        return complaintRepository.findAllByOrderByCreatedAtDesc().stream()
                .map(this::mapComplaintToDto)
                .collect(Collectors.toList());
    }

    public ComplaintResponseDto getComplaintById(Long complaintId) {
        Complaint complaint = complaintRepository.findById(complaintId)
                .orElseThrow(() -> new IllegalArgumentException("Complaint not found: " + complaintId));
        return mapComplaintToDto(complaint);
    }

    @Transactional
    public ComplaintResponseDto applyAdminOverride(Long complaintId, String adminEmail, OverrideDto dto) {
        Complaint complaint = complaintRepository.findById(complaintId)
                .orElseThrow(() -> new IllegalArgumentException("Complaint not found: " + complaintId));

        String oldStatus = complaint.getStatus().name();
        String oldPriority = complaint.getPriorityLevel().name();

        if (dto.getNewPriority() != null) {
            complaint.setPriorityLevel(Complaint.PriorityLevel.valueOf(dto.getNewPriority().toUpperCase()));
        }
        if (dto.getNewStatus() != null) {
            complaint.setStatus(Complaint.Status.valueOf(dto.getNewStatus().toUpperCase()));
        }
        if (dto.getDepartmentId() != null) {
            departmentRepository.findById(dto.getDepartmentId()).ifPresent(complaint::setDepartment);
        }

        Complaint updated = complaintRepository.save(complaint);

        // Record Audit Trail
        ComplaintStatusHistory history = ComplaintStatusHistory.builder()
                .complaint(updated)
                .previousStatus(oldStatus)
                .newStatus(updated.getStatus().name())
                .changedBy(adminEmail)
                .remarks("Administrative Override: Priority changed from " + oldPriority + " to " + updated.getPriorityLevel() + ". Notes: " + dto.getRemarks())
                .isOverride(true)
                .build();

        historyRepository.save(history);

        return mapComplaintToDto(updated);
    }

    private Department matchDepartment(String category) {
        String catLower = category.toLowerCase();
        if (catLower.contains("water") || catLower.contains("sewer") || catLower.contains("leak") || catLower.contains("plumb")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Department of Environmental Protection").orElse(null);
        } else if (catLower.contains("street") || catLower.contains("traffic") || catLower.contains("parking") || catLower.contains("driveway") || catLower.contains("road")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Department of Transportation").orElse(null);
        } else if (catLower.contains("heat") || catLower.contains("paint") || catLower.contains("window") || catLower.contains("door") || catLower.contains("house")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Department of Housing Preservation").orElse(null);
        } else if (catLower.contains("noise") || catLower.contains("abandoned") || catLower.contains("police") || catLower.contains("encampment")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Police Department").orElse(null);
        } else if (catLower.contains("dirty") || catLower.contains("dumping") || catLower.contains("sanitation") || catLower.contains("waste")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Department of Sanitation").orElse(null);
        } else if (catLower.contains("electric") || catLower.contains("light") || catLower.contains("power")) {
            return departmentRepository.findByDepartmentNameIgnoreCase("Power & Electricity Authority").orElse(null);
        }
        return departmentRepository.findAll().stream().findFirst().orElse(null);
    }

    private ComplaintResponseDto mapComplaintToDto(Complaint c) {
        ComplaintPrediction pred = predictionRepository.findByComplaintId(c.getId()).orElse(null);
        return mapToDto(c, pred, null);
    }

    private ComplaintResponseDto mapToDto(Complaint c, ComplaintPrediction p, PythonAiResponse.PriorityResult prioResult) {
        return ComplaintResponseDto.builder()
                .id(c.getId())
                .userId(c.getUser() != null ? c.getUser().getId() : null)
                .citizenName(c.getUser() != null ? c.getUser().getName() : "Citizen")
                .complaintText(c.getComplaintText())
                .location(c.getLocation())
                .category(c.getComplaintCategory())
                .urgency(c.getUrgencyLevel().name())
                .priority(c.getPriorityLevel().name())
                .confidence(c.getCategoryConfidence())
                .status(c.getStatus().name())
                .departmentName(c.getDepartment() != null ? c.getDepartment().getDepartmentName() : "General Queue")
                .createdAt(c.getCreatedAt())
                .updatedAt(c.getUpdatedAt())
                .priorityScore(p != null ? p.getPriorityScore() : (prioResult != null ? BigDecimal.valueOf(prioResult.getPriority_score()) : BigDecimal.valueOf(2.0)))
                .nliScores(p != null ? p.getNliScores() : "{}")
                .handlingGuidance(prioResult != null ? prioResult.getHandling_guidance() : "Administrative Review")
                .targetSlaHours(prioResult != null ? prioResult.getTarget_sla_hours() : 48)
                .needsHumanReview(prioResult != null ? prioResult.getNeeds_human_review() : false)
                .build();
    }
}

