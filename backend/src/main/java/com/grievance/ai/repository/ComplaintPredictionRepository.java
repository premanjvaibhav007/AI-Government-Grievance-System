package com.grievance.ai.repository;

import com.grievance.ai.model.ComplaintPrediction;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;
import java.util.Optional;

@Repository
public interface ComplaintPredictionRepository extends JpaRepository<ComplaintPrediction, Long> {
    Optional<ComplaintPrediction> findByComplaintId(Long complaintId);
}

